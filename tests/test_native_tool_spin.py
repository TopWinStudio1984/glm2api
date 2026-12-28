from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from glmstudio.glmcompat.services.glm_client import GLMWebClient, UpstreamAPIError, _KEEPALIVE
from glmstudio.glmcompat.services.translator import (
    GLMEventAccumulator,
    convert_messages,
    resolve_request_web_meta,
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
            self.assertEqual(resolve_request_web_meta("glm-5.4", "high", False), ("glm-5.4", "thinking", "high"))
            meta = resolve_request_web_meta("glm-5.4-think", None, True)
            self.assertIsNotNone(meta)
            assert meta is not None
            self.assertEqual(meta[1], "deep_thinking")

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


class SpinAndStreamRetryTests(unittest.TestCase):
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

    def test_native_spin_aborts_with_502(self):
        client = self._client()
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
            with self.assertRaises(UpstreamAPIError) as ctx:
                client.chat_completion({"model": "glm-5.4", "messages": [], "tools": TOOLS, "stream": False})
            self.assertEqual(ctx.exception.status_code, 502)

    def test_stream_preread_retries_reasoning_only_then_succeeds(self):
        client = self._client()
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

        calls = {"n": 0}

        def fake_once(payload):
            calls["n"] += 1
            if calls["n"] < 3:
                def bad():
                    raise UpstreamAPIError(502, "上游模型仅输出思考内容")
                    yield  # pragma: no cover
                return bad()

            def good():
                yield b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n'
                yield b"data: [DONE]\n\n"

            return good()

        client._stream_chat_once = fake_once  # type: ignore[attr-defined]
        with patch.dict(os.environ, {"GLM_STREAM_PREREAD_MAX_ROUNDS": "3"}):
            chunks = list(client.stream_chat_completion({"model": "glm-5.4", "tools": TOOLS}))
        self.assertEqual(calls["n"], 3)
        self.assertEqual(chunks[0], b'data: {"choices":[{"delta":{"content":"OK"}}]}\n\n')


if __name__ == "__main__":
    unittest.main()
