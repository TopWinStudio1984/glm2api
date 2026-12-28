from __future__ import annotations

import base64
import codecs
import gzip
import hashlib
import http.client
import json
import os
import socket
import mimetypes
import queue
import re
import threading
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from email.generator import _make_boundary # type: ignore
from io import BufferedReader, BytesIO
from logging import Logger
from typing import Callable

from .. import __version__
from ..config import AppConfig
from ..logging_utils import debug_dump
from ..utils.tool_protocol import (
    NATIVE_IMAGE_TOOL_NAMES,
    extract_local_image_paths,
    serialize_tool_call_block,
    strip_local_image_path_hints,
)
from .glm_auth import GLMAccessTokenManager, build_sign
from .translator import (
    BLOCKED_NATIVE_TOOL_NAMES,
    GLMEventAccumulator,
    SERVER_SIDE_TOOL_NAMES,
    convert_messages,
    extract_recent_user_url,
    filter_tools,
    parse_tool_choice_policy,
    resolve_chat_mode,
    resolve_networking,
    resolve_request_web_meta,
    resolve_upstream_model,
)


FILE_UPLOAD_URL_SUFFIX = "/productivity-api/file/chat_upload"
FILE_SIZE_LIMIT = 100 * 1024 * 1024
FILE_UPLOAD_CACHE_MAX = 256
# Sentinel: yielded by _iter_sse_events when upstream has no data for a while,
# so generate() can send an SSE keepalive comment to the client.
_KEEPALIVE = object()
KEEPALIVE_INTERVAL = 30  # seconds
# Abort upstream turns that only run the web assistant's own built-in tools.
# Threshold 1 aborts on the FIRST native tool call (e.g. open_url), instead of
# waiting ~40s for a second one before even starting a retry.
NATIVE_TOOL_SPIN_THRESHOLD = int(os.environ.get("GLM_NATIVE_TOOL_SPIN_THRESHOLD", "1"))
STREAM_REASONING_HOLD_MAX_CHARS = int(os.environ.get("GLM_STREAM_REASONING_HOLD_CHARS", "16000"))


def _native_tool_spin_threshold() -> int:
    return max(1, int(os.environ.get("GLM_NATIVE_TOOL_SPIN_THRESHOLD", str(NATIVE_TOOL_SPIN_THRESHOLD))))


def _is_inline_image(part: object) -> bool:
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return False
    image = part.get("image_url")
    return isinstance(image, dict) and str(image.get("url", "")).startswith("data:image/")


IMAGE_SIZE_TO_ASPECT_RATIO = {
    "1024x1024": "1:1",
    "1024x1536": "2:3",
    "1536x1024": "3:2",
    "1024x1792": "9:16",
    "1792x1024": "16:9",
}


class UpstreamAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str, payload: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload or {}


class NativeToolSpinError(UpstreamAPIError):
    """Upstream executed its own built-in tools instead of client tool calls."""


class QueueTimeoutError(RuntimeError):
    pass


@dataclass(slots=True)
class QueueLease:
    ticket: int
    release_callback: Callable[[int], None]
    released: bool = False

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.release_callback(self.ticket)


class ConcurrentRequestQueue:
    def __init__(self, logger: Logger, wait_timeout: int, max_concurrency: int) -> None:
        self.logger = logger
        self.wait_timeout = wait_timeout
        self.max_concurrency = max(1, max_concurrency)
        self._condition = threading.Condition()
        self._next_ticket = 0
        self._serving_ticket = 0
        self._released_tickets: set[int] = set()

    def acquire(self, request_name: str) -> QueueLease:
        with self._condition:
            ticket = self._next_ticket
            self._next_ticket += 1
            queue_ahead = max(0, ticket - (self._serving_ticket + self.max_concurrency) + 1)
            start = time.monotonic()

            if queue_ahead > 0:
                self.logger.info("请求进入 GLM 队列 ticket=%s ahead=%s request=%s", ticket, queue_ahead, request_name)

            while ticket >= self._serving_ticket + self.max_concurrency:
                remaining = self.wait_timeout - (time.monotonic() - start)
                if remaining <= 0:
                    raise QueueTimeoutError(
                        f"GLM 队列等待超时，前方仍有 {ticket - (self._serving_ticket + self.max_concurrency) + 1} 个请求，请稍后重试。"
                    )
                self._condition.wait(timeout=remaining)

            active_slots = ticket - self._serving_ticket + 1
            self.logger.info(
                "请求获得 GLM 执行槽位 ticket=%s active=%s/%s request=%s",
                ticket,
                active_slots,
                self.max_concurrency,
                request_name,
            )
            return QueueLease(ticket=ticket, release_callback=self._release)

    def _release(self, ticket: int) -> None:
        with self._condition:
            self._released_tickets.add(ticket)
            while self._serving_ticket in self._released_tickets:
                self._released_tickets.remove(self._serving_ticket)
                self._serving_ticket += 1
            self.logger.info("请求离开 GLM 执行槽位 ticket=%s", ticket)
            self._condition.notify_all()


class GLMWebClient:
    def __init__(self, config: AppConfig, logger: Logger) -> None:
        self.config = config
        self.logger = logger
        self.logger.info(
            "GLM 网页客户端版本=%s build=%s",
            __version__,
            os.environ.get("GLM_BUILD_REVISION", "unknown")[:12],
        )
        self.auth = GLMAccessTokenManager(config=config, logger=logger)
        self.request_queue = ConcurrentRequestQueue(
            logger=logger,
            wait_timeout=config.glm_queue_wait_timeout,
            max_concurrency=config.glm_max_concurrency,
        )
        # Cache uploaded cloud file metadata by content hash so multi-turn
        # conversations do not re-upload the same image/file on every request.
        self._file_ref_cache: dict[str, dict[str, object]] = {}

    def _resolve_tools(self, openai_payload: dict[str, object]) -> tuple[list[dict[str, object]] | None, set[str] | None]:
        raw_tools = list(openai_payload.get("tools", [])) if isinstance(openai_payload.get("tools"), list) else None # type: ignore
        blocked_tool_names = {
            name.strip()
            for name in self.config.blocked_tool_names
            if name.strip()
        } | BLOCKED_NATIVE_TOOL_NAMES
        filtered_tools = filter_tools(raw_tools, blocked_tool_names)
        if raw_tools and len(raw_tools) != len(filtered_tools or []):
            blocked_names: list[str] = []
            for tool in raw_tools:
                fn = tool.get("function", {})
                tool_name = str(fn.get("name", "")).strip()
                if tool_name in blocked_tool_names:
                    blocked_names.append(tool_name)
            if blocked_names:
                self.logger.info("已过滤不受支持的工具: %s", ", ".join(blocked_names))
        names = {tool["function"]["name"] for tool in filtered_tools or []}  # type: ignore[index]
        policy = parse_tool_choice_policy(openai_payload.get("tool_choice"), names)
        if policy["mode"] == "none":
            return None, set()
        if policy["mode"] == "specific":
            names.intersection_update({str(policy["tool_name"])})
        return filtered_tools, names if raw_tools else None

    def chat_completion(self, payload: dict[str, object]) -> tuple[dict[str, object], str | None]:
        # Same-account retry for transient native-tool loops / empty turns before
        # escalating to cross-account failover in public_api.call_with_failover.
        # Native-tool spin is retried with an explicit corrective instruction and
        # bounded budget (repeating the identical prompt deterministically loops).
        spin_retries_left = max(0, int(os.environ.get("GLM_NATIVE_SPIN_RETRIES", "3")))
        max_attempts = max(1, int(os.environ.get("GLM_CHAT_SAME_ACCOUNT_RETRIES", str(spin_retries_left + 1))))
        last_exc: UpstreamAPIError | None = None
        attempt_payload = payload
        for attempt in range(max_attempts):
            try:
                return self._chat_completion_once(attempt_payload)
            except UpstreamAPIError as exc:
                if exc.status_code != 502:
                    raise
                last_exc = exc
                is_spin = isinstance(exc, NativeToolSpinError)
                if attempt + 1 >= max_attempts or (is_spin and spin_retries_left <= 0):
                    break
                if is_spin:
                    spin_retries_left -= 1
                attempt_payload = self._payload_with_retry_hint(attempt_payload, exc, self._resolve_tools(attempt_payload)[0])
                self.logger.warning(
                    "非流式上游未产出有效内容，准备重试 attempt=%s/%s error=%s",
                    attempt + 1,
                    max_attempts,
                    str(exc)[:200],
                )
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _example_tool_call(tools: list[dict[str, object]] | None) -> str:
        for tool in tools or []:
            function = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(function, dict):
                continue
            name = str(function.get("name") or "").strip()
            schema = function.get("parameters")
            properties = schema.get("properties") if isinstance(schema, dict) else None
            required = schema.get("required") if isinstance(schema, dict) else None
            if not name or not isinstance(properties, dict):
                continue
            keys = [str(k) for k in (required or []) if str(k) in properties] or list(properties)[:1]
            arguments = {
                key: 80 if str(properties[key].get("type")) == "integer" else (
                    0.01 if str(properties[key].get("type")) == "number" else "."
                )
                for key in keys if isinstance(properties[key], dict)
            }
            return serialize_tool_call_block(name, arguments)
        return ""

    def _payload_with_retry_hint(
        self,
        payload: dict[str, object],
        exc: UpstreamAPIError,
        tools: list[dict[str, object]] | None = None,
    ) -> dict[str, object]:
        """Keep the last real user turn intact, including attachment error handling."""
        cloned = dict(payload)
        cloned["_glm_retry_count"] = int(payload.get("_glm_retry_count") or 0) + 1
        messages = [dict(m) for m in list(payload.get("messages", [])) if isinstance(m, dict)]  # type: ignore[union-attr]
        if isinstance(exc, NativeToolSpinError):
            spin_tools = exc.payload.get("native_tool_names", [])
            spin_names = [str(n) for n in spin_tools] if isinstance(spin_tools, list) else []
            preferred_tools = self._preferred_client_tools(tools)
            example = self._example_tool_call(preferred_tools or tools)
            example_text = f" Emit exactly this structure (replace placeholder values as needed):\n{example}" if example else ""
            hint = (
                "[Proxy correction] Only the declared client DSML tools below can act on the user's machine, "
                "files, commands, URLs, and images. Do not use any other tool channel. Do not narrate a plan; "
                f"emit one DSML tool call directly in visible assistant text.{example_text}"
            )
            if NATIVE_IMAGE_TOOL_NAMES.intersection(spin_names):
                cloned["_glm_image_fallback"] = True
                local_paths: set[str] = set()
                for msg in messages:
                    if msg.get("role") == "user":
                        local_paths.update(extract_local_image_paths(msg.get("content")))
                for i, msg in enumerate(messages):
                    if msg.get("role") == "user":
                        path_list = sorted(local_paths)
                        notes = [
                            f"[客户端本地图像路径（非 URL，仅供客户端 exec_command 工具读取）: {p}]"
                            for p in path_list
                        ]
                        messages[i] = {
                            **msg,
                            "content": strip_local_image_path_hints(msg.get("content"), local_paths),
                            "_glm_notes": list(msg.get("_glm_notes") or []) + notes,
                        }
                exec_name = next((n for n in ("exec_command", "bash", "shell") if n in preferred_tools), None)
                read_step = (
                    f" To inspect local files or image pixels on the user's machine, call `{exec_name}` via DSML now."
                    if exec_name
                    else " Call a declared client tool to inspect local files if needed."
                )
                hint += (
                    " No image pixels are attached on this retry. Work from the image details already visible earlier, "
                    f"or read local files with the declared client tool.{read_step}"
                )
            elif "open_url" in spin_names:
                hint += (
                    " Attached image pixels in this conversation are directly visible to you—inspect them directly. "
                    "Local paths are files on the user's machine, not URLs; read them only with a declared client tool."
                )
            elif any("sandbox" in name for name in spin_names):
                hint += (
                    " Execute all commands only via the declared client shell/command tool."
                )
        else:
            hint = (
                "[Proxy correction] Your previous attempt produced no visible answer or tool call. "
                "Respond immediately in the visible reply with a concrete DSML tool call (preferred) or a concise answer."
            )
        messages.append({"role": "developer", "content": hint})
        cloned["messages"] = messages
        return cloned

    @staticmethod
    def _preferred_client_tools(tools: list[dict[str, object]] | None) -> list[dict[str, object]]:
        preferred_order = ("exec_command", "bash", "shell", "write_stdin", "apply_patch", "view_image")
        ordered: list[dict[str, object]] = []
        for name in preferred_order:
            for tool in tools or []:
                fn = tool.get("function") if isinstance(tool, dict) else None
                if isinstance(fn, dict) and fn.get("name") == name:
                    ordered.append(tool)
        return ordered

    def _chat_completion_once(self, payload: dict[str, object]) -> tuple[dict[str, object], str | None]:
        _, allowed_tool_names = self._resolve_tools(payload)
        lease = self.request_queue.acquire(f"chat:{payload.get('model', 'unknown')}")
        try:
            response, assistant_id = self._open_chat_stream(payload, preferred_account_index=self._get_preferred_account_index(lease.ticket))
        except Exception:
            lease.release()
            raise
        accumulator = GLMEventAccumulator(
            model=str(payload["model"]),
            allowed_tool_names=allowed_tool_names,
            fallback_tool_url=extract_recent_user_url(list(payload.get("messages", []))), # type: ignore[arg-type]
            debug_enabled=self.config.debug_dump_all,
            logger=self.logger,
        )
        try:
            for event in self._iter_sse_events(response):
                if event is _KEEPALIVE or not event:
                    continue
                status = event.get("status")
                self._raise_for_event_error(event, stream=False)
                accumulator.consume_event(event)
                self._check_native_tool_spin(accumulator)
                if status in {"finish", "intervene"}:
                    result = accumulator.build_response()
                    choice = (result.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    if not message.get("content") and not message.get("tool_calls"):
                        raise UpstreamAPIError(
                            502,
                            "上游返回空回复（仅思考内容，无正文或工具调用），请重试",
                        )
                    return result, accumulator.conversation_id
            result = accumulator.build_response()
            choice = (result.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            if not message.get("content") and not message.get("tool_calls"):
                raise UpstreamAPIError(
                    502,
                    "上游连接提前结束且未返回正文或工具调用（仅思考内容），请重试",
                )
            return result, accumulator.conversation_id
        finally:
            response.close() # type: ignore
            self.delete_conversation(accumulator.conversation_id, assistant_id=assistant_id)
            lease.release()

    def generate_images(self, payload: dict[str, object]) -> dict[str, object]:
        lease = self.request_queue.acquire(f"image:{payload.get('model', self.config.glm_image_model_name)}")
        try:
            response, assistant_id = self._open_image_stream(payload, preferred_account_index=self._get_preferred_account_index(lease.ticket))
        except Exception:
            lease.release()
            raise

        accumulator = GLMEventAccumulator(
            model=str(payload.get("model", self.config.glm_image_model_name)),
            debug_enabled=self.config.debug_dump_all,
            logger=self.logger,
        )
        try:
            for event in self._iter_sse_events(response):
                if not event:
                    continue
                status = event.get("status")
                accumulator.consume_event(event)
                if status == "finish":
                    return self._build_images_response(payload, event, accumulator)

            return self._build_images_response(payload, {}, accumulator)
        finally:
            response.close() # type: ignore
            self.delete_conversation(accumulator.conversation_id, assistant_id=assistant_id)
            lease.release()

    def stream_chat_completion(self, payload: dict[str, object]):
        """Open the upstream stream and pre-read until visible content/tool call is produced.

        Doing pre-read synchronously means early upstream native-tool loops or empty
        reasoning-only failures raise UpstreamAPIError BEFORE headers are sent to the
        caller, so public_api.call_with_failover can switch to another account.
        """
        spin_retries_left = max(0, int(os.environ.get("GLM_NATIVE_SPIN_RETRIES", "3")))
        max_pre_read_rounds = max(1, int(os.environ.get("GLM_STREAM_PREREAD_MAX_ROUNDS", str(spin_retries_left + 1))))
        last_exc: UpstreamAPIError | None = None
        attempt_payload = payload
        for round_idx in range(max_pre_read_rounds):
            iterator = self._stream_chat_once(attempt_payload)
            pending: list[bytes] = []
            try:
                for item in iterator:
                    pending.append(item)
                    # Reasoning is held back by _stream_chat_once until client-visible
                    # output/tool calls exist, so any data chunk here is client-visible
                    # output or a terminal status.
                    if item != b": keepalive\n\n":
                        break
                else:
                    raise UpstreamAPIError(502, "上游流式响应提前结束（未产出内容或工具调用）")
            except UpstreamAPIError as exc:
                last_exc = exc
                is_spin = isinstance(exc, NativeToolSpinError)
                if round_idx + 1 >= max_pre_read_rounds or (is_spin and spin_retries_left <= 0):
                    try:
                        iterator.close()
                    except Exception:
                        pass
                    break
                if is_spin:
                    spin_retries_left -= 1
                attempt_payload = self._payload_with_retry_hint(attempt_payload, exc, self._resolve_tools(attempt_payload)[0])
                self.logger.warning(
                    "流式预读未产出有效内容，准备重试 round=%s/%s error=%s",
                    round_idx + 1,
                    max_pre_read_rounds,
                    str(exc)[:200],
                )
                try:
                    iterator.close()
                except Exception:
                    pass
                continue
            except Exception:
                try:
                    iterator.close()
                except Exception:
                    pass
                raise

            def chained(first: list[bytes] = pending, rest=iterator):
                try:
                    yield from first
                    yield from rest
                finally:
                    try:
                        rest.close()
                    except Exception:
                        pass

            return chained()

        assert last_exc is not None
        raise last_exc

    def _stream_chat_once(self, payload: dict[str, object]):
        _, allowed_tool_names = self._resolve_tools(payload)
        lease = self.request_queue.acquire(f"stream:{payload.get('model', 'unknown')}")
        try:
            response, assistant_id = self._open_chat_stream(
                payload,
                preferred_account_index=self._get_preferred_account_index(lease.ticket),
            )
        except Exception:
            lease.release()
            raise

        accumulator = GLMEventAccumulator(
            model=str(payload["model"]),
            allowed_tool_names=allowed_tool_names,
            fallback_tool_url=extract_recent_user_url(list(payload.get("messages", []))),  # type: ignore[arg-type]
            debug_enabled=self.config.debug_dump_all,
            logger=self.logger,
        )
        released_reasoning_len = 0

        def release_pending_reasoning() -> list[bytes]:
            nonlocal released_reasoning_len
            full = accumulator.last_full_reasoning or ""
            pending = full[released_reasoning_len:] if len(full) >= released_reasoning_len else full
            released_reasoning_len = len(full)
            if not pending:
                return []
            payload_chunk = {
                "id": accumulator.response_id,
                "object": "chat.completion.chunk",
                "created": accumulator.created,
                "model": accumulator.model,
                "choices": [{"index": 0, "delta": {"reasoning_content": pending}, "finish_reason": None}],
            }
            return [("data: " + json.dumps(payload_chunk, ensure_ascii=False) + "\n\n").encode("utf-8")]

        def generate():
            saw_terminal_status = False
            try:
                for event in self._iter_sse_events(response):
                    if event is _KEEPALIVE:
                        yield b": keepalive\n\n"
                        continue
                    if not event:
                        continue
                    self._raise_for_event_error(event, stream=True)
                    chunks, status = accumulator.consume_event(event)
                    self._check_native_tool_spin(accumulator)

                    # Hold reasoning while the model has produced only thinking so far;
                    # release held reasoning right before visible text/tool calls.
                    if accumulator.has_client_output() or len(accumulator.last_full_reasoning) >= STREAM_REASONING_HOLD_MAX_CHARS:
                        for chunk in release_pending_reasoning():
                            yield chunk
                        for chunk in chunks:
                            yield chunk.encode("utf-8")

                    if status in {"finish", "intervene"}:
                        saw_terminal_status = True
                        tail_chunks = accumulator.finalize(
                            status=status,
                            last_error=event.get("last_error") if isinstance(event.get("last_error"), dict) else None,
                        )
                        if accumulator.has_client_output():
                            for chunk in release_pending_reasoning():
                                yield chunk
                            for chunk in tail_chunks:
                                yield chunk.encode("utf-8")
                        else:
                            # Only reasoning and no visible output/tools: raise so
                            # pre-read retry or caller failover can retry cleanly.
                            err_reason = (
                                "上游模型仅输出思考内容，未产出正文或工具调用"
                            )
                            self.logger.warning(
                                "流式空产出保护触发 model=%s reasoning_len=%s native_tools=%s",
                                accumulator.model,
                                len(accumulator.last_full_reasoning),
                                accumulator.unallowed_native_tool_count,
                            )
                            raise UpstreamAPIError(502, err_reason)
                        return

                tail_chunks = accumulator.finalize(status="stop", incomplete_eof=True)
                if not accumulator.has_client_output():
                    raise UpstreamAPIError(
                        502,
                        "上游连接提前结束且未返回正文或工具调用（仅思考内容），请重试",
                    )
                for chunk in release_pending_reasoning():
                    yield chunk
                for chunk in tail_chunks:
                    yield chunk.encode("utf-8")
                self.logger.warning(
                    "上游 SSE 未收到 finish/intervene 即 EOF text_len=%s reasoning_len=%s",
                    len(accumulator.last_full_text),
                    len(accumulator.last_full_reasoning),
                )
            finally:
                response.close()  # type: ignore
                self.delete_conversation(accumulator.conversation_id, assistant_id=assistant_id)
                lease.release()

        return generate()

    def _check_native_tool_spin(self, accumulator: GLMEventAccumulator) -> None:
        if accumulator.has_native_tool_spin(threshold=_native_tool_spin_threshold()):
            self.logger.warning(
                "检测到上游原生内置工具空转（未产出客户端工具/正文），中止并触发重试 model=%s native_calls=%s tools=%s",
                accumulator.model,
                accumulator.unallowed_native_tool_count,
                accumulator.unallowed_native_tool_summary,
            )
            raise NativeToolSpinError(
                502,
                f"上游模型调用内置工具({accumulator.unallowed_native_tool_summary})未调用客户端工具，已自动中止以便重试",
                payload={"native_tool_names": sorted(accumulator.unallowed_native_tool_names)},
            )

    def _raise_for_event_error(self, event: dict[str, object], stream: bool) -> None:
        status = str(event.get("status", "")).strip().lower()
        last_error = event.get("last_error")
        event_error = self._extract_event_error(event)
        if status != "error" and not event_error and not isinstance(last_error, dict):
            return

        error_payload: dict[str, object] = {}
        if isinstance(last_error, dict):
            error_payload.update(last_error)
        if isinstance(event_error, dict):
            error_payload.update(event_error)
        if not error_payload:
            # Event-level status is "error" but no actual error payload.
            # GLM internally sets status "error" on intermediate events during
            # tool execution / reasoning.  Without a concrete error payload
            # this is not a real error; log and ignore.
            if status == "error" and self.logger:
                self.logger.debug(
                    "event status=error 但无错误负载, 忽略 (stream=%s)",
                    stream,
                )
            return

        error_code = error_payload.get("error_code", error_payload.get("code"))
        error_message = str(
            error_payload.get("err_msg")
            or error_payload.get("message")
            or ("GLM stream request error" if stream else "GLM request error")
        ).strip()
        detail = f"code={error_code} " if error_code is not None else ""
        raise UpstreamAPIError(
            status_code=502,
            message=f"GLM 上游返回错误 | {detail}{error_message}".strip(),
            payload=error_payload or event,
        )

    def _extract_event_error(self, event: dict[str, object]) -> dict[str, object] | None:
        parts = event.get("parts")
        if not isinstance(parts, list):
            return None
        event_status = str(event.get("status", "")).strip().lower()
        # GLM may mark individual parts (e.g. a reasoning segment) with status
        # "error" while other parts and the overall event are still fine —
        # especially during tool execution where parts finish at different
        # times.  Part-level status "error" is NEVER treated as fatal; it is a
        # normal part lifecycle state, not an actual error.  Only explicit
        # error dicts inside parts are treated as real errors, and even then
        # only when the event-level status is explicitly "error".
        if event_status != "error":
            return None
        # Check for explicit error dicts in parts (these indicate actual errors)
        for part in parts:
            if not isinstance(part, dict):
                continue
            error = part.get("error")
            if isinstance(error, dict) and error:
                return error
            # Log part-level status "error" for debugging but never treat as fatal
            part_status = str(part.get("status", "")).strip().lower()
            if part_status == "error" and self.logger:
                self.logger.debug(
                    "part status=error (event status=%s, 忽略, 非致命)",
                    event_status,
                )
        return None

    def delete_conversation(self, conversation_id: str, assistant_id: str | None = None) -> None:
        if not self.config.glm_delete_conversation:
            return
        if not conversation_id:
            self.logger.warning("跳过删除 GLM 会话：未获取到 conversation_id assistant_id=%s", assistant_id or self.config.glm_assistant_id)
            return

        actual_assistant_id = assistant_id or self.config.glm_assistant_id
        body = json.dumps(
            {
                "assistant_id": actual_assistant_id,
                "conversation_id": conversation_id,
            }
        ).encode("utf-8")
        try:
            def send_request(account_index: int, access_token: str):
                timestamp, nonce, sign = build_sign()
                request = urllib.request.Request(
                    self.config.delete_conversation_url,
                    method="POST",
                    data=body,
                    headers={
                        **self.auth.get_browser_headers(),
                        "Authorization": f"Bearer {access_token}",
                        "Referer": "https://chatglm.cn/main/alltoolsdetail",
                        "X-Nonce": nonce,
                        "X-Sign": sign,
                        "X-Timestamp": timestamp,
                    },
                )
                request.headers["X-Request-Id"] = self.auth.next_request_id_for_account(account_index)
                request.headers["X-Device-Id"] = self.auth.get_device_id_for_account(account_index)
                return urllib.request.urlopen(request, timeout=self.config.request_timeout)

            with self._call_with_account_failover("delete_conversation", send_request) as response: # type: ignore
                payload = self.auth.read_json_response(response)
            status = payload.get("status", payload.get("code"))
            if status not in {0, None}:
                self.logger.warning(
                    "GLM 会话删除返回非成功状态 conversation_id=%s assistant_id=%s payload=%s",
                    conversation_id,
                    actual_assistant_id,
                    payload,
                )
                return
            self.logger.info(
                "已删除 GLM 会话 conversation_id=%s assistant_id=%s",
                conversation_id,
                actual_assistant_id,
            )
        except Exception as exc:
            self.logger.warning(
                "删除 GLM 会话失败 conversation_id=%s assistant_id=%s error=%s",
                conversation_id,
                actual_assistant_id,
                exc,
            )

    def _prepare_chat_attachments(
        self,
        messages: list[dict[str, object]],
        allowed_tools: set[str] | None,
        image_fallback: bool,
        assistant_id: str,
        preferred_account_index: int | None,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Use the same selection for the transcript and the web attachment blocks."""
        coding_tools = bool(allowed_tools)
        can_view_images = "view_image" in (allowed_tools or set())
        last_user = max((i for i, msg in enumerate(messages) if msg.get("role") == "user"), default=-1)
        last_assistant = max((i for i, msg in enumerate(messages) if msg.get("role") == "assistant"), default=-1)
        tool_results: list[str] = []
        current = history = 0
        for i, msg in enumerate(messages):
            role = msg.get("role")
            if role not in ("user", "tool"):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            if role == "tool":
                remaining = [p for p in content if not (isinstance(p, dict) and p.get("type") == "image_url")]
                # Only a fresh view_image result may supply pixels. Do not fetch
                # URLs supplied by tool output or replay previous tool screenshots.
                # view_image is an explicit client request for pixels, so keep it
                # even on image_fallback retries where user attachments are dropped.
                if (
                    i > max(last_user, last_assistant)
                    and msg.get("name") == "view_image"
                    and can_view_images
                ):
                    inline = [p for p in content if _is_inline_image(p)]
                    tool_results.extend(p["image_url"]["url"] for p in inline)
                    if remaining or not inline:
                        remaining.extend(inline)
                    msg = {**msg, "_glm_images_attached": len(inline)}
                if len(remaining) == len(content):
                    messages[i] = msg
                    continue
                if msg.get("name") == "view_image":
                    remaining = [
                        *remaining,
                        {
                            "type": "text",
                            "text": "[该 view_image 工具曾成功返回图像，本次请求未重复附带其像素，并非返回空图像；如需重新查看像素，请使用声明的客户端工具读取文件。]",
                        },
                    ]
                messages[i] = {**msg, "content": remaining}
                continue
            if i == last_user:
                current = sum(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
                if not image_fallback or not current:
                    continue
                remaining = [p for p in content if not (isinstance(p, dict) and p.get("type") == "image_url")]
            else:
                count = sum(isinstance(p, dict) and p.get("type") == "image_url" for p in content)
                history += count
                if not count or not (coding_tools or image_fallback):
                    continue
                remaining = [p for p in content if not (isinstance(p, dict) and p.get("type") == "image_url")]
            messages[i] = {**msg, "content": remaining}

        refs = self._upload_referenced_files(messages, assistant_id, preferred_account_index, tool_results)
        tool_images = len(tool_results)
        if current or history or tool_images or refs:
            counts = {key: len(items) for block in refs for key, items in block.items() if isinstance(items, list)}
            self.logger.info(
                "附件路由 本轮图片=%s 历史图片=%s 本地引用=%s 转发图片=%s 转发文件=%s 绘图纠偏=%s 工具图片=%s",
                current, history, 0, counts.get("image", 0), counts.get("file", 0), image_fallback, tool_images,
            )
        return messages, refs

    def _open_chat_stream(self, openai_payload: dict[str, object], preferred_account_index: int | None = None):
        requested_model = str(openai_payload.get("model", "glm-4"))
        upstream_model, assistant_id = resolve_upstream_model(requested_model, self.config)
        filtered_tools, allowed_tools = self._resolve_tools(openai_payload)
        messages, refs = self._prepare_chat_attachments(
            list(openai_payload.get("messages", [])),  # type: ignore[arg-type]
            allowed_tools,
            bool(openai_payload.get("_glm_image_fallback")),
            assistant_id,
            preferred_account_index,
        )
        converted_messages = convert_messages(
            messages=messages,
            tools=filtered_tools,
            blocked_tool_names={name.strip() for name in self.config.blocked_tool_names if name.strip()},
            tool_choice=openai_payload.get("tool_choice"),
            server_side_tool_names=SERVER_SIDE_TOOL_NAMES,
        )
        debug_dump(self.logger, self.config.debug_dump_all, "OpenAI 原始 chat 请求 payload", openai_payload)
        debug_dump(self.logger, self.config.debug_dump_all, "转换后的 GLM messages", converted_messages)
        if refs:
            # Official frontend order: text block first, then image/file blocks.
            converted_messages[0]["content"] = list(converted_messages[0]["content"]) + refs # type: ignore
            debug_dump(self.logger, self.config.debug_dump_all, "附加上传引用后的 GLM messages", converted_messages)

        chat_mode = resolve_chat_mode(
            model=requested_model,
            reasoning_effort=openai_payload.get("reasoning_effort"),
            deep_research=openai_payload.get("deep_research"),
        )
        is_explicit_networking = bool(openai_payload.get("web_search")) or "search" in requested_model.lower()
        is_networking = resolve_networking(
            model=requested_model,
            web_search=openai_payload.get("web_search"),
        ) and not filtered_tools
        if filtered_tools and not is_explicit_networking:
            is_networking = False
        meta_data: dict[str, object] = {
            "channel": "",
            "chat_mode": chat_mode,
            "draft_id": "",
            "if_plus_model": upstream_model.startswith("glm-5"),
            "input_question_type": "xxxx",
            "is_networking": is_networking,
            "is_test": False,
            "platform": "pc",
            "quote_log_id": "",
            "cogview": {"rm_label_watermark": False},
        }
        selected_meta = resolve_request_web_meta(
            requested_model,
            openai_payload.get("reasoning_effort"),
            has_client_tools=bool(filtered_tools),
        )
        if selected_meta is not None:
            selected_model, meta_chat_mode, reasoning_effort = selected_meta
            # deep_thinking on tool-enabled -think variants occasionally fixates on
            # native built-in tools. Once a native-tool spin occurred, fall back to
            # main_chat + low for corrective retries instead of repeating 4 deep loops.
            if (
                filtered_tools
                and meta_chat_mode == "deep_thinking"
                and int(openai_payload.get("_glm_retry_count") or 0) >= 1
                and os.environ.get("GLM_THINK_SPIN_DOWNGRADE", "1").strip().lower() not in ("0", "false", "no")
            ):
                meta_chat_mode, reasoning_effort = "main_chat", "low"
            meta_data["selected_model"] = selected_model
            meta_data["chat_mode"] = meta_chat_mode
            meta_data["reasoning_effort"] = reasoning_effort
            # Web frontend sends selected_model + chat_model and an explicit plugin
            # list (empty list = no extra MCP plugins attached).
            meta_data["chat_model"] = selected_model
            meta_data["mcp_list"] = (
                []
                if not is_networking
                else list(os.environ.get("GLM_MCP_LIST", "").split(",")) if os.environ.get("GLM_MCP_LIST", "").strip() else []
            )
            meta_data["mcp_list"] = [item.strip() for item in meta_data["mcp_list"] if isinstance(item, str) and item.strip()]
        else:
            meta_data["chat_model"] = upstream_model
            meta_data["mcp_list"] = []
            meta_data.pop("if_plus_model", None)

        # Real web page uses X-App-Fr: default and Accept: application/json...
        app_fr = "default" if (filtered_tools or selected_meta is not None) else "browser_extension"

        request_body = json.dumps(
            {
                "assistant_id": assistant_id,
                "conversation_id": "",
                "project_id": "",
                "chat_type": "user_chat",
                "messages": converted_messages,
                "meta_data": meta_data,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        self.logger.info(
            "转发请求 model=%s upstream=%s stream=%s",
            requested_model,
            upstream_model,
            openai_payload.get("stream"),
        )
        debug_dump(self.logger, self.config.debug_dump_all, "转发到 GLM 的 chat 原始请求体", request_body)

        def send_request(account_index: int, access_token: str):
            for attempt in range(self.config.glm_busy_max_retries + 1):
                try:
                    timestamp, nonce, sign = build_sign()
                    request = urllib.request.Request(
                        self.config.chat_stream_url,
                        data=request_body,
                        method="POST",
                        headers={
                            **self.auth.get_browser_headers(app_fr=app_fr),
                            "Authorization": f"Bearer {access_token}",
                            "X-Nonce": nonce,
                            "X-Sign": sign,
                            "X-Timestamp": timestamp,
                        },
                    )
                    request.headers["X-Request-Id"] = self.auth.next_request_id_for_account(account_index)
                    request.headers["X-Device-Id"] = self.auth.get_device_id_for_account(account_index)
                    debug_dump(
                        self.logger,
                        self.config.debug_dump_all,
                        f"转发到 GLM 的 chat 请求头 account={account_index} attempt={attempt + 1}",
                        dict(request.header_items()),
                    )
                    return self._prepare_chat_response(
                        urllib.request.urlopen(request, timeout=self.config.request_timeout)
                    )
                except urllib.error.HTTPError as exc:
                    error_payload = self._read_error_payload(exc)
                    if self._should_retry_busy_error(exc.code, error_payload) and attempt < self.config.glm_busy_max_retries:
                        wait_seconds = self.config.glm_busy_retry_interval
                        self.logger.warning(
                            "GLM 正在处理其他对话，等待重试 attempt=%s/%s wait=%.1fs account=%s",
                            attempt + 1,
                            self.config.glm_busy_max_retries,
                            wait_seconds,
                            account_index,
                        )
                        time.sleep(wait_seconds)
                        continue

                    message = self._build_error_message(exc.code, error_payload)
                    raise UpstreamAPIError(status_code=exc.code, message=message, payload=error_payload) from exc

            raise UpstreamAPIError(status_code=429, message="GLM 长时间忙碌，请稍后重试。")

        response = self._call_with_account_failover(
            f"chat:{requested_model}",
            send_request,
            preferred_account_index=preferred_account_index,
        )
        return response, assistant_id

    def _open_image_stream(self, payload: dict[str, object], preferred_account_index: int | None = None):
        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            raise UpstreamAPIError(status_code=400, message="图片生成请求缺少 prompt")

        size = str(payload.get("size", "1024x1024")).strip().lower()
        aspect_ratio = self._resolve_aspect_ratio(size)
        user_model = str(payload.get("model", self.config.glm_image_model_name)).strip() or self.config.glm_image_model_name
        request_body = json.dumps(
            {
                "assistant_id": self.config.glm_image_assistant_id,
                "conversation_id": "",
                "project_id": "",
                "chat_type": "user_chat",
                "meta_data": {
                    "cogview": {
                        "aspect_ratio": aspect_ratio,
                        "style": self._resolve_image_style(payload),
                        "scene": self._resolve_image_scene(payload),
                        "chat_model": "",
                        "rm_label_watermark": False,
                    },
                    "is_test": False,
                    "input_question_type": "xxxx",
                    "channel": "",
                    "draft_id": "",
                    "chat_mode": "",
                    "is_networking": False,
                    "quote_log_id": "",
                    "platform": "pc",
                },
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}],
                    }
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        self.logger.info(
            "转发绘图请求 model=%s assistant_id=%s size=%s n=%s",
            user_model,
            self.config.glm_image_assistant_id,
            size,
            payload.get("n", 1),
        )
        debug_dump(self.logger, self.config.debug_dump_all, "OpenAI 原始 image 请求 payload", payload)
        debug_dump(self.logger, self.config.debug_dump_all, "转发到 GLM 的 image 原始请求体", request_body)

        def send_request(account_index: int, access_token: str):
            timestamp, nonce, sign = build_sign()
            request = urllib.request.Request(
                self.config.chat_stream_url,
                data=request_body,
                method="POST",
                headers={
                    **self.auth.get_browser_headers(),
                    "Authorization": f"Bearer {access_token}",
                    "X-Nonce": nonce,
                    "X-Sign": sign,
                    "X-Timestamp": timestamp,
                },
            )
            request.headers["X-Request-Id"] = self.auth.next_request_id_for_account(account_index)
            request.headers["X-Device-Id"] = self.auth.get_device_id_for_account(account_index)
            debug_dump(
                self.logger,
                self.config.debug_dump_all,
                f"转发到 GLM 的 image 请求头 account={account_index}",
                dict(request.header_items()),
            )
            try:
                return self._prepare_chat_response(urllib.request.urlopen(request, timeout=self.config.request_timeout))
            except urllib.error.HTTPError as exc:
                error_payload = self._read_error_payload(exc)
                message = self._build_error_message(exc.code, error_payload)
                raise UpstreamAPIError(status_code=exc.code, message=message, payload=error_payload) from exc

        response = self._call_with_account_failover(
            f"image:{user_model}",
            send_request,
            preferred_account_index=preferred_account_index,
        )
        return response, self.config.glm_image_assistant_id

    def _prepare_chat_response(self, response):
        content_type = response.headers.get("Content-Type", "").lower()
        if "application/json" in content_type:
            payload = self.auth.read_json_response(response)
            debug_dump(self.logger, self.config.debug_dump_all, "GLM 非流式原始 JSON 响应", payload)
            status = payload.get("status")
            message = str(payload.get("message", "")).strip()
            if status not in (0, None) or message:
                raise UpstreamAPIError(
                    status_code=502,
                    message=self._build_error_message(200, payload),
                    payload=payload,
                )

            response_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            return BufferedReader(BytesIO(response_body))

        return self._wrap_stream_response(response)

    def _build_images_response(
        self,
        request_payload: dict[str, object],
        final_event: dict[str, object],
        accumulator: GLMEventAccumulator,
    ) -> dict[str, object]:
        requested_count = self._coerce_positive_int(request_payload.get("n"), default=1, maximum=10)
        response_format = str(request_payload.get("response_format", "url")).strip().lower()
        created = int(time.time())

        data: list[dict[str, object]] = []
        ordered_parts = list(accumulator.parts_by_logic_id.values())
        ordered_parts.sort(key=lambda item: str(item.get("logic_id", "")))

        for part in ordered_parts:
            if len(data) >= requested_count:
                break
            if not isinstance(part, dict):
                continue
            part_status = str(part.get("status", ""))
            if part_status != "finish":
                continue
            content_items = part.get("content", [])
            if not isinstance(content_items, list):
                continue
            for content in content_items:
                if len(data) >= requested_count:
                    break
                if not isinstance(content, dict) or content.get("type") != "image":
                    continue
                images = content.get("image", [])
                if not isinstance(images, list):
                    continue
                revised_prompt = str(content.get("code", "")).strip() or None
                for image in images:
                    if len(data) >= requested_count:
                        break
                    if not isinstance(image, dict):
                        continue
                    image_url = str(image.get("image_url", "")).strip()
                    if not image_url:
                        continue
                    item: dict[str, object] = {}
                    if response_format == "b64_json":
                        item["b64_json"] = self._download_image_as_base64(image_url)
                    else:
                        item["url"] = image_url
                    if revised_prompt:
                        item["revised_prompt"] = revised_prompt
                    data.append(item)

        if not data:
            raise UpstreamAPIError(
                status_code=502,
                message="GLM 绘图请求已完成，但未返回可用图片结果。",
                payload=final_event,
            )

        self.logger.info("绘图完成 返回图片数=%s", len(data))
        return {
            "created": created,
            "data": data,
        }

    def _resolve_aspect_ratio(self, size: str) -> str:
        normalized = size.strip().lower()
        if normalized in IMAGE_SIZE_TO_ASPECT_RATIO:
            return IMAGE_SIZE_TO_ASPECT_RATIO[normalized]
        if re.fullmatch(r"\d+x\d+", normalized):
            width_str, height_str = normalized.split("x", 1)
            width = max(int(width_str), 1)
            height = max(int(height_str), 1)
            return f"{width}:{height}"
        return "1:1"

    def _resolve_image_style(self, payload: dict[str, object]) -> str:
        style = str(payload.get("style", "none")).strip().lower()
        return style if style else "none"

    def _resolve_image_scene(self, payload: dict[str, object]) -> str:
        scene = str(payload.get("scene", "none")).strip().lower()
        return scene if scene else "none"

    def _coerce_positive_int(self, value: object, default: int, maximum: int) -> int:
        try:
            parsed = int(value) if value is not None else default # type: ignore
        except (TypeError, ValueError):
            parsed = default
        return max(1, min(parsed, maximum))

    def _download_image_as_base64(self, image_url: str) -> str:
        try:
            with urllib.request.urlopen(image_url, timeout=self.config.request_timeout) as response:
                image_bytes = response.read()
            return base64.b64encode(image_bytes).decode("ascii")
        except Exception as exc:
            raise UpstreamAPIError(status_code=502, message=f"下载图片失败: {image_url} error={exc}") from exc

    def _iter_sse_events(self, response):
        pending = ""
        decoder = codecs.getincrementaldecoder("utf-8")("ignore")

        def emit_block(block: str):
            lines = [line for line in block.split("\n") if line.startswith("data:")]
            if not lines:
                return None
            payload = "\n".join(line[5:].strip() for line in lines)
            debug_dump(self.logger, self.config.debug_dump_all, "GLM 原始 SSE block", block)
            if payload == "[DONE]":
                return "[DONE]"
            try:
                parsed = json.loads(payload)
                debug_dump(self.logger, self.config.debug_dump_all, "GLM 解析后的 SSE payload", parsed)
                return parsed
            except json.JSONDecodeError:
                self.logger.debug("忽略无法解析的 SSE 片段: %s", payload)
                return None

        # Never mutate the socket timeout during response.read(): a timed-out
        # http.client/BufferedReader becomes unusable ("cannot read from timed
        # out object"). Read in a daemon thread and poll with queue timeout so
        # idle keepalives never break the stream.
        read_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        stop_reading = threading.Event()

        def reader() -> None:
            try:
                while not stop_reading.is_set():
                    chunk = response.read(4096)
                    if not chunk:
                        read_queue.put(("eof", b""))
                        return
                    read_queue.put(("data", chunk))
            except http.client.IncompleteRead as exc:
                read_queue.put(("incomplete", exc))
            except Exception as exc:  # noqa: BLE001
                if not stop_reading.is_set():
                    read_queue.put(("error", exc))

        threading.Thread(target=reader, name="glm-sse-reader", daemon=True).start()
        try:
            while True:
                try:
                    kind, value = read_queue.get(timeout=KEEPALIVE_INTERVAL)
                except queue.Empty:
                    self.logger.debug("上游 SSE 暂无数据（keepalive），继续等待")
                    yield _KEEPALIVE
                    continue

                if kind == "error":
                    raise value  # type: ignore[misc]

                stop_after_chunk = kind in {"eof", "incomplete"}
                if kind == "incomplete":
                    exc = value
                    raw_chunk = exc.partial or b""  # type: ignore[union-attr]
                    stop_after_chunk = True
                    self.logger.warning("上游 SSE 连接提前断开 bytes=%s", len(raw_chunk))
                elif kind == "data":
                    raw_chunk = value  # type: ignore[assignment]
                else:
                    raw_chunk = b""

                if raw_chunk:
                    pending += decoder.decode(raw_chunk, False).replace("\r\n", "\n")

                    while "\n\n" in pending:
                        block, pending = pending.split("\n\n", 1)
                        event = emit_block(block.strip())
                        if event == "[DONE]":
                            return
                        if event is not None:
                            yield event

                if stop_after_chunk:
                    break
        finally:
            stop_reading.set()
            try:
                response.close()
            except Exception:
                pass

        remaining = decoder.decode(b"", True)
        if remaining:
            pending += remaining

        if pending.strip():
            event = emit_block(pending.strip())
            if event not in (None, "[DONE]"):
                yield event

    def _upload_referenced_files(
        self,
        messages: list[dict[str, object]],
        assistant_id: str | None = None,
        preferred_account_index: int | None = None,
        tool_images: list[str] | None = None,
    ) -> list[dict[str, object]]:
        last_user_index = -1
        for idx, message in enumerate(messages):
            if str(message.get("role", "")).strip() == "user":
                last_user_index = idx

        pending: list[tuple[str, bool, bool]] = []
        for msg_idx, message in enumerate(messages):
            if str(message.get("role", "")).strip() != "user":
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "image_url":
                    image_info = item.get("image_url")
                    url = image_info.get("url") if isinstance(image_info, dict) else None
                    if isinstance(url, str) and url:
                        pending.append((url, True, msg_idx == last_user_index))
                elif item_type == "file":
                    file_info = item.get("file_url")
                    url = file_info.get("url") if isinstance(file_info, dict) else None
                    if isinstance(url, str) and url:
                        pending.append((url, False, msg_idx == last_user_index))

        pending.extend((url, True, True) for url in tool_images or [])
        if not pending:
            return []

        metas: list[dict[str, object]] = []
        seen_keys: set[tuple[bool, str]] = set()
        seen_file_ids: set[tuple[bool, str]] = set()
        for url, is_image, is_latest_user in pending:
            dedup_key = (is_image, url)
            if dedup_key in seen_keys:
                continue
            try:
                meta = self._upload_file_reference(
                    url,
                    is_image=is_image,
                    assistant_id=assistant_id,
                    preferred_account_index=preferred_account_index,
                )
                if meta:
                    seen_keys.add(dedup_key)
                    # Different data URLs can hit the same content-hash cache entry.
                    file_key = (is_image, str(meta["file_id"]))
                    if file_key in seen_file_ids:
                        continue
                    seen_file_ids.add(file_key)
                    metas.append(meta)
            except UpstreamAPIError as exc:
                if is_latest_user:
                    raise
                self.logger.warning(
                    "历史消息附件上传失败已跳过 (image=%s): %s",
                    is_image,
                    str(exc)[:300],
                )

        if not metas:
            return []

        images: list[dict[str, object]] = []
        files: list[dict[str, object]] = []
        for meta in metas:
            file_url = str(meta.get("file_url") or "")
            file_name = str(meta.get("file_name") or "attachment")
            file_size = meta.get("file_size") or 0
            order = len(images) + len(files)
            if meta.get("is_image"):
                images.append({
                    "file_id": meta.get("file_id"),
                    "file_name": file_name,
                    "file_size": file_size,
                    "file_url": file_url,
                    "image_url": meta.get("image_url") or file_url,
                    "url": meta.get("url") or file_url,
                    "order": order,
                    "width": 0,
                    "height": 0,
                })
            else:
                files.append({
                    "file_id": meta.get("file_id"),
                    "file_name": file_name,
                    "file_url": file_url,
                    "file_size": file_size,
                    "url": meta.get("url") or file_url,
                    "order": order,
                    "width": 0,
                    "height": 0,
                })

        blocks: list[dict[str, object]] = []
        if images:
            blocks.append({"type": "image", "image": images})
        if files:
            blocks.append({"type": "file", "file": files})
        return blocks

    def _ordered_logged_in_accounts(self, preferred_account_index: int | None) -> list[int]:
        account_count = self.auth.get_account_count()
        start = (
            preferred_account_index % account_count
            if preferred_account_index is not None and account_count > 0
            else self.auth.get_current_account_index()
        )
        ordered = [(start + offset) % account_count for offset in range(account_count)]
        return [idx for idx in ordered if not self.auth.is_guest_account(idx)]

    def _upload_file_reference(
        self,
        file_url: str,
        is_image: bool,
        assistant_id: str | None = None,
        preferred_account_index: int | None = None,
    ) -> dict[str, object] | None:
        try:
            filename, mime_type, payload = self._fetch_file_payload(file_url)
        except Exception as exc:
            raise UpstreamAPIError(400, f"读取附件失败 ({self._short_url_label(file_url)}): {exc}") from exc

        payload_hash = hashlib.sha256(payload).hexdigest()
        cache_key = f"{'img' if is_image else 'file'}:{payload_hash}"
        cached = self._file_ref_cache.get(cache_key)
        if cached is not None:
            self.logger.debug("命中附件上传缓存 filename=%s bytes=%s", filename, len(payload))
            return cached

        candidates = self._ordered_logged_in_accounts(preferred_account_index)
        if not candidates:
            raise UpstreamAPIError(
                400,
                "图片/文件附件上传失败：官网新上传接口（/productivity-api/file/chat_upload）"
                "拒绝游客 token，请在 glm2api 后台配置已登录的 GLM 账号（refresh_token）后重试。",
            )

        assistant_id = assistant_id or self.config.glm_assistant_id
        upload_url = f"{self.config.glm_base_url}{FILE_UPLOAD_URL_SUFFIX}"
        if os.environ.get("GLM_FILE_UPLOAD_URL"):
            upload_url = os.environ["GLM_FILE_UPLOAD_URL"].strip() or upload_url

        last_error: Exception | None = None
        for account_index in candidates:
            body, boundary = self._build_multipart(
                filename, mime_type, payload, assistant_id=assistant_id
            )
            debug_dump(
                self.logger,
                self.config.debug_dump_all,
                "准备上传附件",
                {
                    "url": self._short_url_label(file_url),
                    "filename": filename,
                    "mime_type": mime_type,
                    "bytes": len(payload),
                    "account_index": account_index,
                },
            )

            try:
                access_token = self.auth.get_access_token_for_account(account_index)
                timestamp, nonce, sign = build_sign()
                headers = self.auth.get_browser_headers(app_fr="default")
                headers.pop("Content-Type", None)
                headers.update({
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Referer": "https://chatglm.cn/",
                    "X-Nonce": nonce,
                    "X-Sign": sign,
                    "X-Timestamp": timestamp,
                })
                request = urllib.request.Request(
                    upload_url,
                    method="POST",
                    data=body,
                    headers=headers,
                )
                request.headers["X-Request-Id"] = self.auth.next_request_id_for_account(account_index)
                request.headers["X-Device-Id"] = self.auth.get_device_id_for_account(account_index)
                with urllib.request.urlopen(request, timeout=self.config.request_timeout) as response:
                    data = self.auth.read_json_response(response)
            except urllib.error.HTTPError as exc:
                error_payload = self._read_error_payload(exc)
                message = self._build_error_message(exc.code, error_payload)
                last_error = UpstreamAPIError(status_code=exc.code, message=message, payload=error_payload)
                if exc.code in (401, 403):
                    continue
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                break

            result = data.get("result")
            if not isinstance(result, dict):
                result = {}
            file_id = result.get("file_id") or result.get("source_id")
            uploaded_url = result.get("file_url") or result.get("url") or ""
            message = str(data.get("message") or "")
            if file_id and uploaded_url:
                meta: dict[str, object] = {
                    "is_image": is_image,
                    "file_id": file_id,
                    "file_name": str(result.get("file_name") or filename),
                    "file_size": result.get("file_size") or len(payload),
                    "file_type": result.get("file_type") or mime_type,
                    "file_url": uploaded_url,
                    "image_url": result.get("image_url") or uploaded_url,
                    "url": uploaded_url,
                }
                if len(self._file_ref_cache) >= FILE_UPLOAD_CACHE_MAX:
                    oldest_key = next(iter(self._file_ref_cache))
                    self._file_ref_cache.pop(oldest_key, None)
                self._file_ref_cache[cache_key] = meta
                return meta

            status_inner = data.get("status")
            error_text = message or f"上传响应缺少 file_id (status={status_inner})"
            status_code = 401 if status_inner == 40103 or "login" in error_text.lower() else 502
            last_error = UpstreamAPIError(status_code=status_code, message=error_text, payload=data)
            if status_code == 401:
                continue
            break

        err_msg = str(last_error)[:300] if last_error else "未知错误"
        self.logger.warning(
            "上传附件失败 url=%s filename=%s error=%s",
            self._short_url_label(file_url),
            locals().get("filename", "unknown"),
            err_msg,
        )
        if isinstance(last_error, UpstreamAPIError):
            raise last_error
        raise UpstreamAPIError(502, f"附件上传失败: {err_msg}") from last_error

    @staticmethod
    def _short_url_label(url: str) -> str:
        if url.startswith("data:"):
            header = url.split(",", 1)[0]
            return f"{header},<base64 omitted>"
        if len(url) > 120:
            return url[:120] + "..."
        return url

    def _fetch_file_payload(self, file_url: str) -> tuple[str, str, bytes]:
        if file_url.startswith("data:"):
            header, encoded = file_url.split(",", 1)
            mime_type = header.split(";")[0][5:] or "application/octet-stream"
            extension = mimetypes.guess_extension(mime_type) or ".bin"
            payload = base64.b64decode(encoded)
            if len(payload) > FILE_SIZE_LIMIT:
                raise ValueError("文件超过 100MB，拒绝上传。")
            return f"upload-{uuid.uuid4().hex}{extension}", mime_type, payload

        parsed = urllib.parse.urlparse(file_url)
        filename = parsed.path.rsplit("/", 1)[-1] or f"upload-{uuid.uuid4().hex}.bin"
        with urllib.request.urlopen(file_url, timeout=self.config.request_timeout) as response:
            payload = response.read(FILE_SIZE_LIMIT + 1)
            if len(payload) > FILE_SIZE_LIMIT:
                raise ValueError("文件超过 100MB，拒绝上传。")
            mime_type = response.headers.get_content_type()
        mime_type = mime_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        return filename, mime_type, payload

    def _build_multipart(
        self,
        filename: str,
        mime_type: str,
        payload: bytes,
        assistant_id: str,
        boundary: str | None = None,
    ) -> tuple[bytes, str]:
        boundary = boundary or _make_boundary()
        safe_name = filename.replace('"', "_").replace("\r", "").replace("\n", "")
        parts: list[bytes] = []
        for field_name, value in (("from", "claw"), ("assistant_id", assistant_id)):
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                    f"{value}\r\n"
                ).encode("utf-8")
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
                f"Content-Type: {mime_type}\r\n\r\n"
            ).encode("utf-8")
            + payload
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts), boundary

    def _wrap_stream_response(self, response):
        content_encoding = response.headers.get("Content-Encoding", "").lower()
        if content_encoding == "gzip":
            return BufferedReader(gzip.GzipFile(fileobj=response))
        return response

    def _read_error_payload(self, error: urllib.error.HTTPError) -> dict[str, object]:
        try:
            raw_body = error.read()
            content_encoding = error.headers.get("Content-Encoding", "").lower()

            if content_encoding == "gzip":
                raw_body = gzip.decompress(raw_body)

            text = raw_body.decode("utf-8", errors="ignore")
        except Exception as exc:
            return {"message": f"读取上游错误响应失败: {exc}"}
        try:
            payload = json.loads(text)
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
        return {"message": text}

    def _should_retry_busy_error(self, status_code: int, payload: dict[str, object]) -> bool:
        if status_code != 429:
            return False
        message = str(payload.get("message", ""))
        # 10061 (quota/rate limit) will not recover by sleeping on the same account
        # for 60s; let it bubble up so _call_with_account_failover refreshes guest
        # tokens or switches to another account immediately. Only retry genuine
        # conversation-concurrency busy errors here.
        return "请等待其他对话生成完毕" in message

    def _build_error_message(self, status_code: int, payload: dict[str, object]) -> str:
        message = str(payload.get("message", "")).strip()
        inner_status = payload.get("status")
        rid = payload.get("rid")
        parts = [f"GLM 请求失败 HTTP {status_code}"]
        if inner_status is not None:
            parts.append(f"status={inner_status}")
        if message:
            parts.append(message)
        if rid:
            parts.append(f"rid={rid}")
        return " | ".join(parts)

    def _get_preferred_account_index(self, ticket: int) -> int | None:
        account_count = self.auth.get_account_count()
        if account_count <= 0:
            return None
        return ticket % account_count

    def _call_with_account_failover(
        self,
        request_name: str,
        operation: Callable[[int, str], object],
        preferred_account_index: int | None = None,
    ):
        account_count = self.auth.get_account_count()
        if account_count <= 0:
            raise RuntimeError("没有可用的 GLM 账号或游客 token 配置")
        start_index = preferred_account_index % account_count if preferred_account_index is not None else self.auth.get_current_account_index()
        last_exc: Exception | None = None

        for offset in range(account_count):
            account_index = (start_index + offset) % account_count
            guest_retry_limit = self.config.glm_guest_max_retries if self.auth.is_guest_account(account_index) else 0
            for attempt in range(guest_retry_limit + 1):
                try:
                    access_token = self.auth.get_access_token_for_account(account_index)
                    return operation(account_index, access_token)
                except Exception as exc:
                    last_exc = exc
                    should_switch = self.auth.should_switch_account(exc)
                    if should_switch:
                        self.auth.invalidate_account(account_index)
                    if should_switch and attempt < guest_retry_limit:
                        self.logger.warning(
                            "游客账号请求失败，重新获取游客 ck 重试 attempt=%s/%s request=%s account=%s error=%s",
                            attempt + 1,
                            guest_retry_limit,
                            request_name,
                            account_index,
                            exc,
                        )
                        continue
                    if not should_switch or account_count == 1:
                        raise
                    self.auth.advance_account(account_index, f"{request_name}: {exc}")
                    break

        self.auth.reset_account_cycle()
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"账号轮换失败：{request_name}")
