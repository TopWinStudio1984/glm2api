from __future__ import annotations

import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from glmstudio.glmcompat.services.glm_client import (
    ConcurrentRequestQueue,
    GLMWebClient,
    NativeToolSpinError,
    UpstreamAPIError,
    _KEEPALIVE,
)
from glmstudio.glmcompat.services.responses_adapter import responses_to_openai
from glmstudio.glmcompat.services.translator import (
    GLMEventAccumulator,
    convert_messages,
    extract_text_content,
    resolve_request_web_meta,
    serialize_tool_call_block,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec_command",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        },
    }
]


def _text_event(text: str, status: str = "init") -> dict:
    return {
        "status": status,
        "parts": [{"logic_id": "t1", "status": status, "content": [{"type": "text", "text": text}]}],
    }


def _native_tool_event(name: str, tool_id: str, status: str = "init") -> dict:
    return {
        "status": status,
        "parts": [
            {
                "logic_id": "n_" + tool_id,
                "status": status,
                "content": [{"type": "tool_calls", "tool_calls": {"id": tool_id, "name": name, "arguments": '{"url":"https://example.com"}'}}],
            }
        ],
    }


class PrefixStreamingTests(unittest.TestCase):
    def test_short_prose_emitted_immediately(self):
        for text in ("Hi", "好的", "好的，马上处理", "你好！有什么可以帮你的吗？"):
            acc = GLMEventAccumulator(model="glm-5.4", allowed_tool_names={"exec_command"})
            chunks, _ = acc.consume_event(_text_event(text))
            emitted = "".join(
                json.loads(c[6:])["choices"][0]["delta"].get("content", "")
                for c in chunks
                if c.startswith("data: ") and not c.strip() == "data: [DONE]"
            )
            self.assertEqual(emitted, text)
            self.assertTrue(acc.has_client_output())

    def test_failure_report_suppressed_and_tool_call_emitted(self):
        report = "状态：未完成。内置工具调用失败（工具调用轮数已达上限 3/3）。\n"
        dsml = (
            '<|DSML|tool_calls><|DSML|invoke name="exec_command">'
            '<|DSML|parameter name="cmd"><![CDATA[ls -la]]></|DSML|parameter>'
            "</|DSML|invoke></|DSML|tool_calls>"
        )
        acc = GLMEventAccumulator(model="glm-5.4", allowed_tool_names={"exec_command"})
        all_chunks: list[str] = []
        full = ""
        for i in range(0, len(report + dsml), 5):
            piece = (report + dsml)[i : i + 5]
            full += piece
            chunks, _ = acc.consume_event(_text_event(piece))
            all_chunks.extend(chunks)
        chunks, status = acc.consume_event(
            {
                "status": "finish",
                "parts": [
                    {
                        "logic_id": "t1",
                        "status": "finish",
                        "content": [{"type": "text", "text": report + dsml}],
                    }
                ],
            }
        )
        all_chunks.extend(chunks)
        all_chunks.extend(acc.finalize(status))

        text = ""
        tool_deltas = []
        for raw in all_chunks:
            if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
                continue
            payload = json.loads(raw[6:])
            for ch in payload.get("choices", []):
                delta = ch.get("delta") or {}
                text += delta.get("content") or ""
                tool_deltas.extend(delta.get("tool_calls") or [])
        self.assertEqual(text, "")
        self.assertEqual(len(tool_deltas), 1)
        self.assertEqual(tool_deltas[0]["function"]["name"], "exec_command")
        self.assertIn("ls -la", tool_deltas[0]["function"]["arguments"])

    def test_failure_report_without_tools_yields_empty_so_client_retries(self):
        report = "状态：未完成。工具调用失败，工具调用轮数已达上限 3/3，未能返回结果。"
        acc = GLMEventAccumulator(model="glm-5.4", allowed_tool_names={"exec_command"})
        acc.consume_event(_text_event(report, status="finish"))
        msg = acc.build_response()["choices"][0]["message"]
        self.assertIsNone(msg["content"])
        self.assertFalse(msg.get("tool_calls"))


class WebMetaAndHistoryTests(unittest.TestCase):
    def test_tools_force_low_effort_main_chat_unless_deep_requested(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GLM_TOOLS_ALLOW_HIGH_EFFORT", None)
            self.assertEqual(resolve_request_web_meta("glm-5.4", "high", True), ("glm-5.4", "main_chat", "low"))
            self.assertEqual(resolve_request_web_meta("glm-5.4", None, True), ("glm-5.4", "main_chat", "low"))
            self.assertEqual(resolve_request_web_meta("glm-5.3", "high", True), ("glm-5.3", "main_chat", "low"))
            self.assertEqual(resolve_request_web_meta("glm-5.4", "high", False), ("glm-5.4", "thinking", "high"))
            # 显式 -think 变体绕过带工具强制 low 的限制，进入 deep_thinking 高思考深度
            self.assertEqual(resolve_request_web_meta("glm-5.4-think", "high", True), ("glm-5.4", "deep_thinking", "high"))
            self.assertEqual(resolve_request_web_meta("glm-5.3-think", "high", True), ("glm-5.3", "deep_thinking", "high"))
            self.assertEqual(resolve_request_web_meta("glm-5.3-think", None, True), ("glm-5.3", "deep_thinking", "max"))
            self.assertEqual(resolve_request_web_meta("glm-5.4-think", "max", True), ("glm-5.4", "deep_thinking", "max"))

    def test_think_variants_exposed_in_web_models(self):
        from glmstudio.pool import WEB_MODELS

        for model in ("glm-5.4-think", "glm-5.3-think", "glm-5.3-flash-think"):
            self.assertIn(model, WEB_MODELS)

    def test_prior_open_url_spin_narration_removed_from_transcript(self):
        msgs = [
            {"role": "user", "content": "查看项目目录"},
            {
                "role": "assistant",
                "content": "I keep calling open_url by mistake. The open_url tool is not available. I must use exec_command.",
            },
            {"role": "user", "content": "继续"},
        ]
        prompt = convert_messages(msgs, TOOLS)[0]["content"][0]["text"]  # type: ignore[index]
        self.assertNotIn("I keep calling open_url", prompt)
        self.assertIn("查看项目目录", prompt)


class WebClientTestCase(unittest.TestCase):
    def _client(self) -> GLMWebClient:
        client = object.__new__(GLMWebClient)
        import logging

        client.logger = logging.getLogger("test.native_spin")

        class _Cfg:
            debug_dump_all = False
            blocked_tool_names: list[str] = []

        client.config = _Cfg()
        client.delete_conversation = lambda *a, **k: None  # type: ignore[attr-defined]
        return client


class SpinAndStreamRetryTests(WebClientTestCase):
    def test_native_spin_aborts_with_502(self):
        client = WebClientTestCase()._client()
        client._resolve_tools = lambda payload: (TOOLS, {"exec_command"})  # type: ignore[attr-defined]

        class _Q:
            def acquire(self, _name):
                class _L:
                    ticket = 1

                    def release(self):
                        pass

                return _L()

        client.request_queue = _Q()  # type: ignore[attr-defined]
        client._get_preferred_account_index = lambda ticket: None  # type: ignore[attr-defined]

        class _Resp:
            def close(self):
                pass

        events = [
            _native_tool_event("open_url", "u1"),
            _native_tool_event("open_url", "u2"),
            _text_event("never reached", status="finish"),
        ]
        client._open_chat_stream = lambda *a, **k: (_Resp(), "aid")  # type: ignore[attr-defined]
        client._iter_sse_events = lambda resp: iter(events)  # type: ignore[attr-defined]
        with patch.dict(os.environ, {"GLM_NATIVE_TOOL_SPIN_THRESHOLD": "2"}):
            with self.assertRaises(NativeToolSpinError) as ctx:
                client.chat_completion({"model": "glm-5.4", "messages": [], "tools": TOOLS, "stream": False})
            self.assertEqual(ctx.exception.status_code, 502)
            self.assertIn("open_url", str(ctx.exception))

    def test_default_spin_threshold_aborts_on_first_native_call(self):
        acc = GLMEventAccumulator(model="glm-5.4", allowed_tool_names={"exec_command"})
        acc.consume_event(_native_tool_event("open_url", "u1"))
        client = self._client()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GLM_NATIVE_TOOL_SPIN_THRESHOLD", None)
            with self.assertRaises(NativeToolSpinError) as ctx:
                client._check_native_tool_spin(acc)
            self.assertIn("open_url", str(ctx.exception))
            self.assertIn("open_url", acc.unallowed_native_tool_summary)

    def test_stream_spin_retry_appends_correction_not_identical_prompt(self):
        client = self._client()
        calls: list[list[dict]] = []

        def fake_once(payload):
            calls.append(list(payload.get("messages", [])))
            if len(calls) == 1:
                def bad():
                    raise NativeToolSpinError(502, "上游模型调用内置工具(open_url)")
                    yield  # pragma: no cover
                return bad()

            def good():
                yield b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
                yield b"data: [DONE]\n\n"

            return good()

        client._stream_chat_once = fake_once  # type: ignore[attr-defined]
        with patch.dict(os.environ, {"GLM_NATIVE_SPIN_RETRIES": "1"}):
            chunks = list(client.stream_chat_completion({"model": "glm-5.4", "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[0]), 1)
        self.assertEqual(len(calls[1]), 2)
        self.assertIn("Proxy correction", calls[1][-1]["content"])
        self.assertTrue(chunks)

    def test_stream_spin_exhausts_fast_without_endless_identical_retries(self):
        client = self._client()
        calls = {"n": 0}

        def fake_once(_payload):
            calls["n"] += 1
            def bad():
                raise NativeToolSpinError(502, "上游模型调用内置工具(open_url)")
                yield  # pragma: no cover
            return bad()

        client._stream_chat_once = fake_once  # type: ignore[attr-defined]
        with patch.dict(os.environ, {"GLM_NATIVE_SPIN_RETRIES": "1", "GLM_STREAM_PREREAD_MAX_ROUNDS": "5"}):
            with self.assertRaises(NativeToolSpinError):
                list(client.stream_chat_completion({"model": "glm-5.4", "messages": [], "tools": TOOLS}))
        self.assertEqual(calls["n"], 2)


class ImageRoutingReplayTests(WebClientTestCase):
    def setUp(self):
        client = self._client()
        client.config.model_aliases = {}
        client.config.glm_assistant_id = "test-assistant"
        client.config.glm_busy_max_retries = 0
        client.config.chat_stream_url = "https://example.invalid/chat"
        client.config.request_timeout = 5
        client.auth = MagicMock()
        client.auth.get_account_count.return_value = 1
        client.auth.is_guest_account.return_value = False
        client.auth.get_browser_headers.return_value = {}
        client.request_queue = ConcurrentRequestQueue(client.logger, 5, 1)
        self.client = client
        self.payload = {
            "model": "glm-5.4", "tools": TOOLS,
            "messages": [
                {"role": "user", "content": [self.image("old")]},
                {"role": "assistant", "content": "收到"},
                {"role": "user", "content": [
                    {"type": "text", "text": "修改界面代码"}, self.image("new"),
                    {"type": "file", "file_url": {"url": "doc"}},
                ]},
            ],
        }

    @staticmethod
    def image(name):
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + name}}

    def replay(self, spin=None, stream=True):
        def upload(url, is_image, **kwargs):
            name = url.split(",")[-1]
            return {"is_image": is_image, "file_id": name, "file_url": f"https://example.invalid/{name}"}

        events = [_native_tool_event(spin, "n1")] if spin else []
        answer = serialize_tool_call_block("exec_command", {"cmd": "pwd"}) if spin else "收到"
        events.append(_text_event(answer, status="finish"))
        responses = []
        for event in events:
            response = io.BytesIO(f"data: {json.dumps(event)}\n\n".encode())
            response.headers = {}
            responses.append(response)
        original = json.dumps(self.payload)
        with patch.object(self.client, "_upload_file_reference", side_effect=upload) as uploads, \
                patch("urllib.request.urlopen", side_effect=responses) as send, \
                self.assertLogs(self.client.logger, "INFO") as logs:
            if stream:
                result = b"".join(self.client.stream_chat_completion(self.payload)).decode()
            else:
                result = json.dumps(self.client.chat_completion(self.payload)[0])
        self.assertEqual(original, json.dumps(self.payload))
        self.assertEqual(len(events), send.call_count)
        if spin:
            self.assertIn("tool_calls", result)
            self.assertIn("exec_command", result)
            self.assertIn("pwd", result)
        self.uploads = [call.args[0] for call in uploads.call_args_list]
        self.logs = "\n".join(logs.output)
        self.assertNotIn("base64", self.logs)
        bodies = [json.loads(call.args[0].data) for call in send.call_args_list]
        self.assertNotIn("base64", json.dumps(bodies))
        return [{part["type"]: part[part["type"]] for part in body["messages"][0]["content"]} for body in bodies]

    def test_edit_image_retry_drops_pixels_but_preserves_text_and_files(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                first, retry = self.replay("edit_image", stream)
                self.assertEqual([i["file_id"] for i in first["image"]], ["new"])
                self.assertIn("本轮图片=1 历史图片=1 本地引用=0 转发图片=1", self.logs)
                self.assertIn("转发图片=0 转发文件=1 绘图纠偏=True", self.logs)
                self.assertEqual(self.uploads, ["data:image/png;base64,new", "doc", "doc"])
                self.assertNotIn("image", retry)
                self.assertEqual(retry["file"], [{**first["file"][0], "order": 0}])
                self.assertIn("修改界面代码", retry["text"])
                self.assertIn("No image pixels", retry["text"])
                for token in ("[图片]", "edit_image", "/path/to/image.png", "IMAGE INPUT SAFETY RULE"):
                    self.assertNotIn(token, retry["text"])

    def test_browser_retry_keeps_both_current_images(self):
        self.payload["messages"][-1]["content"].append(self.image("second"))
        first, retry = self.replay("open_url")
        self.assertEqual([i["file_id"] for i in first["image"]], ["new", "second"])
        self.assertEqual(first["image"], retry["image"])
        self.assertIn('invoke name="exec_command"', retry["text"])
        self.assertIn("not URLs", retry["text"])

    def test_open_url_then_generate_image_recovers_within_budget(self):
        responses = []
        for name in ("open_url", "generate_image", None):
            events = [_native_tool_event(name, "n-" + str(len(responses)))] if name else []
            events.append(_text_event("图片读取完成", status="finish"))
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()
            response = io.BytesIO(body)
            response.headers = {}
            responses.append(response)
        def upload(url, is_image, **kwargs):
            file_id = url.split(",")[-1]
            return {"is_image": is_image, "file_id": file_id, "file_url": f"https://example.invalid/{file_id}"}

        with patch.object(self.client, "_upload_file_reference", side_effect=upload), \
                patch("urllib.request.urlopen", side_effect=responses) as send, \
                patch.dict(os.environ, {"GLM_NATIVE_SPIN_RETRIES": "2"}):
            chunks = b"".join(self.client.stream_chat_completion(self.payload)).decode()
        self.assertEqual(send.call_count, 3)
        self.assertIn("图片读取完成", chunks)
        retry_bodies = [json.loads(call.args[0].data) for call in send.call_args_list[1:]]
        self.assertIn("image", [b["type"] for b in retry_bodies[0]["messages"][0]["content"]])
        self.assertNotIn("image", [b["type"] for b in retry_bodies[1]["messages"][0]["content"]])

    def test_edit_image_then_sandbox_recovers_without_local_path(self):
        self.payload["messages"][-1]["content"][0]["text"] = (
            '读取图片 <image name=[Image #1] path="/data/shot.png"> 提取信息 </image>'
        )
        responses = []
        for name in ("edit_image", "execute_sandbox_code", None):
            events = [_native_tool_event(name, "n-" + str(len(responses)))] if name else []
            events.append(_text_event("读取完成", status="finish"))
            response = io.BytesIO("".join(f"data: {json.dumps(e)}\n\n" for e in events).encode())
            response.headers = {}
            responses.append(response)

        def upload(url, is_image, **kwargs):
            file_id = url.split(",")[-1]
            return {"is_image": is_image, "file_id": file_id, "file_url": f"https://example.invalid/{file_id}"}

        with patch.object(self.client, "_upload_file_reference", side_effect=upload), \
                patch("urllib.request.urlopen", side_effect=responses) as send, \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GLM_NATIVE_SPIN_RETRIES", None)
            os.environ.pop("GLM_STREAM_PREREAD_MAX_ROUNDS", None)
            chunks = b"".join(self.client.stream_chat_completion(self.payload)).decode()
        self.assertEqual(send.call_count, 3)
        self.assertIn("读取完成", chunks)
        bodies = [json.loads(call.args[0].data) for call in send.call_args_list]
        last_text = bodies[2]["messages"][0]["content"][0]["text"]
        self.assertNotIn("image", [b["type"] for b in bodies[2]["messages"][0]["content"]])
        self.assertIn("/data/shot.png", last_text)
        self.assertIn("非 URL", last_text)
        self.assertIn("exec_command", last_text)
        self.assertIn("No image pixels", last_text)

    def test_view_image_result_forwarded_once_without_base64_text(self):
        self.payload = responses_to_openai({
            "model": "glm-5.4",
            "tools": [{"type": "function", "name": name} for name in ("exec_command", "view_image")],
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": '<image path="/tmp/shot.png">分析布局'},
                    {"type": "input_image", "image_url": "data:image/png;base64,original"},
                ]},
                {"type": "function_call", "name": "view_image", "call_id": "c1", "arguments": {}},
                {"type": "function_call_output", "call_id": "c1", "output": [
                    {"type": "input_text", "text": "局部截图"},
                    {"type": "input_image", "image_url": "data:image/png;base64,crop"},
                    {"type": "input_image", "image_url": "https://example.invalid/untrusted"},
                ]},
            ],
        })
        first, retry = self.replay("image_gen")
        self.assertEqual(
            self.uploads,
            ["data:image/png;base64,original", "data:image/png;base64,crop", "data:image/png;base64,crop"],
        )
        self.assertEqual([i["file_id"] for i in first["image"]], ["original", "crop"])
        self.assertIn("工具图片=1", self.logs)
        # Explicit view_image pixels are still forwarded on fallback retries so
        # the model never concludes that view_image returned an empty image.
        self.assertIn("crop", [i["file_id"] for i in retry["image"]])
        self.assertIn("局部截图", retry["text"])
        self.assertIn("图像像素已作为本轮视觉附件附带", retry["text"])
        self.payload["messages"].append({"role": "user", "content": "继续下一步"})
        followup, = self.replay()
        self.assertNotIn("image", followup)
        self.assertIn("本次请求未重复附带其像素，并非返回空图像", followup["text"])

    def test_specific_tool_does_not_assume_local_access(self):
        self.payload["messages"][-1]["content"][0]["text"] += '<image path="/tmp/shot.png">'
        self.payload["tools"] = TOOLS + [{"type": "function", "function": {"name": "lookup"}}]
        for choice in ({"function": {"name": "lookup"}}, {"name": "lookup"}):
            self.payload["tool_choice"] = {"type": "function", **choice}
            body, = self.replay()
            self.assertEqual(body["image"][-1]["file_id"], "new")

    def test_codex_path_is_metadata_and_pixels_still_attached(self):
        parts = self.payload["messages"][-1]["content"]
        parts[0]["text"] += '<image name=[Image #1] path="/tmp/shot.png">'
        body, = self.replay()
        self.assertEqual([i["file_id"] for i in body["image"]], ["new"])
        self.assertEqual(self.uploads, ["data:image/png;base64,new", "doc"])
        self.assertIn("/tmp/shot.png", body["text"])
        self.assertIn("非 URL", body["text"])
        self.assertNotIn("/tmp/shot.png", self.logs)
        self.assertIn("本轮图片=1 历史图片=1 本地引用=0 转发图片=1", self.logs)

        parts.append(self.image("other"))
        mixed, = self.replay()
        self.assertEqual(len(mixed["image"]), 2)
        parts.pop()
        self.payload["tool_choice"] = "none"
        disabled, = self.replay()
        self.assertEqual([i["file_id"] for i in disabled["image"]], ["old", "new"])
        del self.payload["tool_choice"], self.payload["tools"]
        plain, = self.replay()
        self.assertEqual(plain["image"], disabled["image"])


class WebSearchDeclarationAndImageTagTests(unittest.TestCase):
    def test_codex_web_search_declaration_does_not_enable_upstream_plugins(self):
        out = responses_to_openai({
            "model": "glm-5.4",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "看一下目录"}]}],
            "tools": [
                {"type": "web_search"},
                {"type": "function", "name": "exec_command", "parameters": {"type": "object", "properties": {}}},
            ],
        })
        self.assertNotIn("web_search", out)
        self.assertEqual([t["function"]["name"] for t in out.get("tools", [])], ["exec_command"])  # type: ignore[index]

    def test_codex_image_tag_stripped_from_text(self):
        content = [
            {"type": "text", "text": '<image name=[Image #1] path="/tmp/shot.png"> 这张图里是什么？ </image>'},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]
        text = extract_text_content(content)
        self.assertNotIn("<image", text)
        self.assertNotIn("path=", text)
        self.assertIn("这张图里是什么？", text)
        self.assertIn("/tmp/shot.png", text)
        self.assertIn("非 URL", text)
        self.assertNotIn("exec_command", text)

    def test_image_with_tools_adds_anti_edit_image_guard(self):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "日志数据查看中，设备中隐藏全部，默认选中第一个设备。"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ]
        prompt = convert_messages(msgs, TOOLS)[0]["content"][0]["text"]  # type: ignore[index]
        self.assertIn("IMAGE INPUT SAFETY RULE", prompt)
        self.assertIn("READ-ONLY", prompt)
        self.assertNotIn("edit_image", prompt)
        self.assertNotIn("<local_image_path>", prompt)

        text_only = convert_messages([{"role": "user", "content": "查看目录"}], TOOLS)[0]["content"][0]["text"]  # type: ignore[index]
        self.assertNotIn("IMAGE INPUT SAFETY RULE", text_only)

    def test_think_spin_retry_downgrades_chat_mode_for_tool_turns(self):
        captured: list[dict] = []

        def capture(urlopen_req, timeout=None):
            captured.append(json.loads(urlopen_req.data))
            raise RuntimeError("stop before stream")

        client = WebClientTestCase()._client()
        client.config.model_aliases = {}
        client.config.glm_assistant_id = "test-assistant"
        client.config.glm_busy_max_retries = 0
        client.config.chat_stream_url = "https://example.invalid/chat"
        client.config.request_timeout = 5
        client.config.glm_guest_max_retries = 0
        client.config.glm_max_retries = 0
        client.auth = MagicMock()
        client.auth.get_account_count.return_value = 1
        client.auth.get_browser_headers.return_value = {}
        client._prepare_chat_response = lambda r: r
        payload = {
            "model": "glm-5.4-think",
            "reasoning_effort": "high",
            "tools": TOOLS,
            "messages": [{"role": "user", "content": "hi"}],
        }
        for extra in ({}, {"_glm_retry_count": 1}):
            with patch("urllib.request.urlopen", side_effect=capture), self.assertRaises(RuntimeError):
                client._open_chat_stream({**payload, **extra}, preferred_account_index=0)
        self.assertEqual(captured[0]["meta_data"]["chat_mode"], "deep_thinking")
        self.assertEqual(captured[0]["meta_data"]["reasoning_effort"], "high")
        self.assertEqual(captured[1]["meta_data"]["chat_mode"], "main_chat")
        self.assertEqual(captured[1]["meta_data"]["reasoning_effort"], "low")

    def test_edit_image_blocked_from_declared_tools(self):
        from glmstudio.glmcompat.utils.tool_protocol import BLOCKED_NATIVE_TOOL_NAMES, filter_tools

        self.assertIn("edit_image", BLOCKED_NATIVE_TOOL_NAMES)
        tools = TOOLS + [{"type": "function", "function": {"name": "edit_image", "parameters": {}}}]
        filtered = filter_tools(tools, BLOCKED_NATIVE_TOOL_NAMES)
        self.assertEqual([t["function"]["name"] for t in filtered or []], ["exec_command"])  # type: ignore[index]

    def test_edit_image_failure_report_suppressed(self):
        from glmstudio.glmcompat.services.translator import looks_like_native_tool_failure_report

        self.assertTrue(looks_like_native_tool_failure_report("edit_image 工具调用失败，未能返回结果"))

    def test_call_with_failover_does_not_fan_out_spin_across_accounts(self):
        import sys
        import types
        from unittest.mock import MagicMock

        added_fa = "fastapi" not in sys.modules
        if added_fa:
            fa = types.ModuleType("fastapi")
            fr = types.ModuleType("fastapi.responses")
            fa.APIRouter = lambda *a, **k: MagicMock()
            fa.Body = lambda *a, **k: None
            fa.Request = MagicMock
            fr.JSONResponse = MagicMock
            fr.StreamingResponse = MagicMock
            sys.modules["fastapi"] = fa
            sys.modules["fastapi.responses"] = fr
        try:
            from glmstudio import public_api
        finally:
            pass

        class _Pool:
            def __init__(self):
                self.calls = 0

            def route_channel(self, _model):
                return "web"

            def candidates(self, *_a, **_k):
                return [type("RT", (), {"is_official": False, "id": self.calls + 1})()]

            def is_client_error(self, _exc):
                return False

            def mark_failure(self, *_a, **_k):
                pass

        pool = _Pool()
        orig = public_api._invoke_chat

        def fake_invoke(rt, payload, stream):
            pool.calls += 1
            raise NativeToolSpinError(502, "native tool spin")

        public_api._invoke_chat = fake_invoke
        try:
            with self.assertRaises(NativeToolSpinError):
                public_api.call_with_failover(pool, {"model": "glm-5.4"}, True)  # type: ignore[arg-type]
        finally:
            public_api._invoke_chat = orig
            if added_fa:
                sys.modules.pop("fastapi", None)
                sys.modules.pop("fastapi.responses", None)
        self.assertEqual(pool.calls, 1)


if __name__ == "__main__":
    unittest.main()
