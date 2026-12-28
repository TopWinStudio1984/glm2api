from __future__ import annotations

import json
import time
import unittest
from pathlib import Path

from glmstudio.glmcompat.services.glm_client import GLMWebClient, _KEEPALIVE
from glmstudio.glmcompat.services.translator import GLMEventAccumulator
from glmstudio.glmcompat.utils.tool_parser import (
    StreamingToolParser,
    parse_tool_calls_from_text,
)

SAMPLE_EVENTS = json.loads(
    (Path(__file__).parent / "fixtures" / "glm45_sample_events.json").read_text(encoding="utf-8")
)


def _collect_stream(acc: GLMEventAccumulator, events: list[dict], finalize_kwargs: dict | None = None):
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict] = []
    saw_error: dict | None = None
    last_status = None
    for event in events:
        chunks, status = acc.consume_event(event)
        last_status = status or last_status
        for raw in chunks:
            if not raw.startswith("data: "):
                continue
            data = json.loads(raw[6:])
            if isinstance(data.get("error"), dict):
                saw_error = data["error"]
                continue
            for choice in data.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                for tc in delta.get("tool_calls") or []:
                    tool_calls.append(tc)
        if status in ("finish", "intervene"):
            break
    for raw in acc.finalize(last_status, **(finalize_kwargs or {})):
        if not raw.startswith("data: ") or raw.strip() == "data: [DONE]":
            continue
        data = json.loads(raw[6:])
        if isinstance(data.get("error"), dict):
            saw_error = data["error"]
            continue
        for choice in data.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                tool_calls.append(tc)
    return "".join(text_parts), "".join(reasoning_parts), tool_calls, saw_error


class AccumulatorDeltaTests(unittest.TestCase):
    def test_real_sample_stream_matches_non_stream(self):
        acc = GLMEventAccumulator(model="glm-4.5")
        text, reasoning, tools, err = _collect_stream(acc, SAMPLE_EVENTS)
        msg = acc.build_response()["choices"][0]["message"]
        self.assertIsNone(err)
        self.assertEqual(text, msg["content"])
        self.assertEqual(reasoning, msg["reasoning_content"])
        self.assertTrue(text.startswith("**春晓即景**"))
        self.assertIn("表达了作者对春天", text)
        self.assertFalse(msg.get("tool_calls"))
        self.assertEqual(tools, [])

    def test_multiple_logic_ids_and_snapshot_overwrite(self):
        events = [
            {"status": "init", "parts": [{"logic_id": "1", "status": "init", "content": [{"type": "text", "text": "Hello"}]}]},
            {"status": "init", "parts": [{"logic_id": "1", "status": "init", "content": [{"type": "text", "text": " world"}]}]},
            {"status": "init", "parts": [{"logic_id": "1", "status": "finish", "content": [{"type": "text", "text": "Hello world!"}]}]},
            {"status": "init", "parts": [{"logic_id": "2", "status": "init", "content": [{"type": "text", "text": "Second"}]}]},
            {"status": "init", "parts": [{"logic_id": "2", "status": "finish", "content": [{"type": "text", "text": "Second block"}]}]},
            {"status": "finish", "parts": [{"logic_id": "2", "status": "finish", "content": [{"type": "text", "text": "Second block"}]}]},
        ]
        acc = GLMEventAccumulator(model="glm-5.4")
        text, _, _, err = _collect_stream(acc, events)
        self.assertIsNone(err)
        msg = acc.build_response()["choices"][0]["message"]
        self.assertEqual(text, msg["content"])
        self.assertEqual(msg["content"], "Hello world!\n\nSecond block")

    def test_reasoning_only_emits_error_not_silent_stop(self):
        events = [
            {"status": "init", "parts": [{"logic_id": "r", "status": "init", "content": [{"type": "think", "think": "thinking..."}]}]},
            {"status": "finish", "parts": [{"logic_id": "r", "status": "finish", "content": [{"type": "think", "think": "thinking..."}]}]},
        ]
        acc = GLMEventAccumulator(model="glm-5.4", allowed_tool_names={"exec_command"})
        text, reasoning, tools, err = _collect_stream(acc, events)
        self.assertEqual(text, "")
        self.assertEqual(reasoning, "thinking...")
        self.assertEqual(tools, [])
        self.assertIsNotNone(err)
        self.assertEqual(err["code"], "empty_completion")


class MalformedDSMLTests(unittest.TestCase):
    SAMPLES = [
        (
            '<|DSML|tool|DSML|invoke name="meter name="ls>="exec_command"> '
            '<|DSML|parameter name="cmd"><![CDATA[ls]]></|DSML|parameter> </|DSML|tool_calls>',
            "ls",
        ),
        (
            '<DSML|tool_callse name="exec_command"><|DSML|parameter name="cmd">'
            '<![CDATA[ls]]></|DSML|parameter></|DSML|tool_calls>',
            "ls",
        ),
        (
            '<DSML|tool_calls><DSML|invoke name="exec_command">'
            '<DSML|parameter name="cmd">ls</DSML|parameter></DSML|invoke></DSML|tool_calls>',
            "ls",
        ),
    ]

    def test_non_stream_malformed(self):
        for text, expected_cmd in self.SAMPLES:
            clean, calls = parse_tool_calls_from_text(text, {"exec_command"})
            self.assertEqual(clean, "")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["function"]["name"], "exec_command")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"cmd": expected_cmd})

    def test_stream_char_by_char_malformed(self):
        for text, expected_cmd in self.SAMPLES:
            parser = StreamingToolParser(allowed_tool_names={"exec_command"})
            visible = []
            for ch in text:
                visible.append(parser.consume(ch))
            tail, _ = parser.flush()
            self.assertEqual("".join(visible) + tail, "")
            self.assertEqual(len(parser.tool_calls), 1)
            self.assertEqual(json.loads(parser.tool_calls[0]["function"]["arguments"]), {"cmd": expected_cmd})

    def test_unparseable_markup_is_not_swallowed(self):
        parser = StreamingToolParser(allowed_tool_names={"exec_command"})
        out = parser.consume("<|DSML|invoke name=") + parser.flush()[0]
        self.assertTrue(out)

    def test_prose_streams_immediately_with_tools(self):
        acc = GLMEventAccumulator(model="glm-5.4", allowed_tool_names={"exec_command"})
        chunks, _ = acc.consume_event(
            {"status": "init", "parts": [{"logic_id": "t", "status": "init", "content": [{"type": "text", "text": "我先说明一下处理步骤。"}]}]}
        )
        contents = [json.loads(c[6:])["choices"][0]["delta"].get("content") for c in chunks]
        self.assertIn("我先说明一下处理步骤。", contents)


class FakeResponse:
    def __init__(self, chunks_with_delay):
        self.chunks_with_delay = list(chunks_with_delay)
        self.closed = False

    def read(self, n):
        if not self.chunks_with_delay:
            time.sleep(0.05)
            return b""
        delay, payload = self.chunks_with_delay.pop(0)
        time.sleep(delay)
        return payload

    def close(self):
        self.closed = True


class KeepaliveSseTests(unittest.TestCase):
    def test_idle_gap_emits_keepalive_and_resumes(self):
        from glmstudio.glmcompat import services

        client = object.__new__(GLMWebClient)
        client.logger = __import__("logging").getLogger("test-sse")
        client.config = type("Cfg", (), {"debug_dump_all": False})()

        body1 = b'data: {"status":"init"}\n\n'
        body2 = b'data: {"status":"finish"}\n\n'
        resp = FakeResponse([(0, body1), (0.5, body2)])

        import glmstudio.glmcompat.services.glm_client as mod
        old = mod.KEEPALIVE_INTERVAL
        mod.KEEPALIVE_INTERVAL = 0.1
        try:
            events = list(client._iter_sse_events(resp))
        finally:
            mod.KEEPALIVE_INTERVAL = old

        self.assertTrue(any(e is _KEEPALIVE for e in events), "expected keepalive during idle gap")
        payloads = [e for e in events if e is not _KEEPALIVE]
        self.assertEqual(payloads, [{"status": "init"}, {"status": "finish"}])
        self.assertTrue(resp.closed)


if __name__ == "__main__":
    unittest.main()
