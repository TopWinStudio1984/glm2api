from __future__ import annotations

import json
import logging
import re
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from .tool_protocol import BLOCKED_NATIVE_TOOL_NAMES

_logger = logging.getLogger("glm2api.tool_parser")

CODE_FENCE_PATTERN = re.compile(r"```[\s\S]*?```")
TOOL_RESULT_PATTERN = re.compile(
    r"<(?:(?:\|DSML\|)|ml_)?tool_result\b[\s\S]*?</(?:(?:\|DSML\|)|ml_)?tool_result>",
    re.IGNORECASE,
)
START_TAG_PATTERN = re.compile(
    r"<(?P<tag>\|?DSML\|tool_calls|\|?DSML\|tool_call\w*|\|?DSML\|tool|\|?DSML\|invoke|tool_calls|tool_call|tool|ml_tool_calls|ml_tool_call)(?=[\s>|])[^>]*>",
    re.IGNORECASE,
)
DSML_TAG_PATTERN = re.compile(
    r"</?(?:\|?DSML\|)(?:[^<>\s|]+\|)*?(?P<name>tool_calls|invoke|parameter|tool_result)\b",
    re.IGNORECASE,
)
DSML_OPEN_TAG_PATTERN = re.compile(
    r"<\|?dsml\|(?:[^<>\s|]+\|)*(?P<name>tool_calls|toolcalls|invoke|parameter|tool_result|toolresult)(?P<name_suffix>[a-z]*)(?P<attrs>[^<>]*?)>",
    re.IGNORECASE,
)
DSML_CLOSE_TAG_PATTERN = re.compile(
    r"</\|?dsml\|(?:[^<>\s|]+\|)*(?P<name>tool_calls|toolcalls|invoke|parameter|tool_result|toolresult)\s*\|?\s*>",
    re.IGNORECASE,
)
DSML_COMPACT_CLOSE_TAG_PATTERN = re.compile(
    r"(?:</\|dsml|<\|/dsml)(?P<name>toolcalls|invoke|parameter|toolresult)\s*\|\s*>",
    re.IGNORECASE,
)
DSML_DOUBLE_PIPE_CLOSE_TAG_PATTERN = re.compile(
    r"<\|\|dsml\|(?P<name>tool_calls|toolcalls|invoke|parameter|tool_result|toolresult)\s*\|?\s*>",
    re.IGNORECASE,
)
DSML_TOOL_CALLS_CLOSE_PATTERN = re.compile(
    r"(?:</\|?dsml\|tool_?calls\s*\|?\s*>|</\|dsmltool_?calls\s*\|\s*>|<\|/dsmltool_?calls\s*\|\s*>)",
    re.IGNORECASE,
)
DSML_TOOL_CALLS_TRAILING_CLOSE_PATTERN = re.compile(
    r"(?:</\|?dsml\|tool_?calls\s*\|?\s*>|</\|dsmltool_?calls\s*\|\s*>|<\|/dsmltool_?calls\s*\|\s*>)",
    re.IGNORECASE,
)
DSML_INVOKE_CLOSE_PATTERN = re.compile(
    r"</(?:\|?dsml\|)?(?:invoke|tool_?calls)\b[^>]*>",
    re.IGNORECASE,
)
LOOSE_PARAM_PATTERN = re.compile(
    r"<[^<>\s]*parameter\b[^>]*?\bname\s*=\s*[\"']([^\"']+)[\"'][^>]*>([\s\S]*?)(?=<[^>]*parameter\b|<[^>]*invoke\b|<[^>]*tool_?calls|</[^>]*>)",
    re.IGNORECASE,
)
LOOSE_NAME_PATTERN = re.compile(r"name\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
PARAM_NAME_TAG_PATTERN = re.compile(r"<param_name>\s*(.*?)\s*</param_name>", re.IGNORECASE | re.DOTALL)
PARAM_VALUE_TAG_PATTERN = re.compile(r"<param_value>\s*(.*?)\s*</param_value>", re.IGNORECASE | re.DOTALL)
TAG_NAME_HINTS = [
    "<|",
    "</|",
    "<DSML|",
    "</DSML|",
    "<|DSML|",
    "</|DSML|",
    "<|DSML|tool_calls",
    "</|DSML|tool_calls",
    "<|DSML|invoke",
    "</|DSML|invoke",
    "<|DSML|parameter",
    "</|DSML|parameter",
    "<|DSML|tool_result",
    "</|DSML|tool_result",
    "<m",
    "</m",
    "<ml_",
    "</ml_",
    "<ml_tool_calls",
    "</ml_tool_calls",
    "<ml_tool_call",
    "</ml_tool_call",
    "<ml_tool_name",
    "</ml_tool_name",
    "<ml_parameters",
    "</ml_parameters",
    "<ml_tool_result",
    "</ml_tool_result",
    "<tool_calls",
    "</tool_calls",
    "<invoke",
    "</invoke",
    "<parameter",
    "</parameter",
]


def _local_name(tag: str) -> str:
    if "}" in tag:
        tag = tag.split("}", 1)[1]
    if ":" in tag:
        tag = tag.split(":", 1)[1]
    return tag.lower()


def _canonical_dsml_name(name: str) -> str:
    normalized = name.lower().replace("_", "")
    if normalized == "toolcalls":
        return "tool_calls"
    if normalized == "toolresult":
        return "tool_result"
    return normalized


def _repair_malformed_dsml(block: str) -> str:
    if "<|" not in block and "]]|>" not in block:
        return block

    repaired = block.replace("]]|>", "]]>")
    if "<![CDATA[" in repaired:
        repaired = re.sub(
            r"(?<!\])\]>(?=</\|dsml\|parameter\b|</\|DSML\|parameter\b|</parameter\b|</\|dsmlparameter\|)",
            "]]>",
            repaired,
            flags=re.IGNORECASE,
        )

    def replace_open(match: re.Match[str]) -> str:
        name = _canonical_dsml_name(match.group("name"))
        attrs = match.group("attrs").rstrip("|").rstrip()
        return f"<|DSML|{name}{attrs}>"

    def replace_close(match: re.Match[str]) -> str:
        return f"</|DSML|{_canonical_dsml_name(match.group('name'))}>"

    repaired = DSML_OPEN_TAG_PATTERN.sub(replace_open, repaired)
    repaired = DSML_CLOSE_TAG_PATTERN.sub(replace_close, repaired)
    repaired = DSML_COMPACT_CLOSE_TAG_PATTERN.sub(replace_close, repaired)
    repaired = DSML_DOUBLE_PIPE_CLOSE_TAG_PATTERN.sub(replace_close, repaired)
    repaired = re.sub(
        r"(?:</\|dsml\|tool_calls|</\|dsmltool_?calls|<\|/dsmltool_?calls)\s*\|?\s*$",
        "</|DSML|tool_calls>",
        repaired,
        flags=re.IGNORECASE,
    )
    return repaired


def _normalize_dsml_to_xml(block: str) -> str:
    repaired = _repair_malformed_dsml(block)
    return DSML_TAG_PATTERN.sub(lambda match: match.group(0).replace("|DSML|", ""), repaired)


def _is_allowed_tool_name(tool_name: str, allowed_tool_names: set[str] | None) -> bool:
    if tool_name in BLOCKED_NATIVE_TOOL_NAMES:
        return False
    return allowed_tool_names is None or tool_name in allowed_tool_names


def _balanced_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _leaf_text(element: ET.Element) -> str:
    return _balanced_text("".join(element.itertext()))


def _coerce_leaf_value(text: str) -> object:
    stripped = text.strip()
    if stripped == "":
        return ""
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            if stripped.startswith("[") and not stripped.endswith("]"):
                try:
                    return json.loads(stripped + "]")
                except json.JSONDecodeError:
                    pass
            return stripped
    if stripped in {"true", "false"}:
        return stripped == "true"
    if stripped == "null":
        return None
    if re.fullmatch(r"-?\d+", stripped):
        try:
            return int(stripped)
        except ValueError:
            return stripped
    if re.fullmatch(r"-?\d+\.\d+", stripped):
        try:
            return float(stripped)
        except ValueError:
            return stripped
    return stripped


def _append_value(mapping: dict[str, object], key: str, value: object) -> None:
    if key not in mapping:
        mapping[key] = value
        return
    existing = mapping[key]
    if isinstance(existing, list):
        existing.append(value)
        return
    mapping[key] = [existing, value]


def _xml_value_to_object(element: ET.Element) -> object:
    children = [child for child in list(element) if isinstance(child.tag, str)]
    if not children:
        return _coerce_leaf_value(_leaf_text(element))

    repeated_item_only = all(_local_name(child.tag) == "item" for child in children)
    if repeated_item_only:
        return [_xml_value_to_object(child) for child in children]

    result: dict[str, object] = {}
    for child in children:
        key = child.attrib.get("name", "").strip() or _local_name(child.tag)
        _append_value(result, key, _xml_value_to_object(child))
    return result


def _extract_tool_name(element: ET.Element) -> str:
    if _local_name(element.tag) == "invoke":
        return element.attrib.get("name", "").strip()
    for tag_name in ("ml_tool_name", "tool_name"):
        tool_name_element = element.find(tag_name)
        if tool_name_element is not None:
            return _leaf_text(tool_name_element)
    return ""


def _extract_arguments(element: ET.Element) -> dict[str, object] | None:
    if _local_name(element.tag) == "invoke":
        parameters: dict[str, object] = {}
        parameter_children = [
            child
            for child in list(element)
            if isinstance(child.tag, str) and _local_name(child.tag) == "parameter"
        ]
        for child in parameter_children:
            key = child.attrib.get("name", "").strip()
            if key:
                _append_value(parameters, key, _xml_value_to_object(child))
        return parameters

    for tag_name in ("ml_parameters", "parameters"):
        parameters_element = element.find(tag_name)
        if parameters_element is not None:
            parsed = _xml_value_to_object(parameters_element)
            if isinstance(parsed, dict):
                return parsed
            return {"value": parsed}
    raw_text = (element.text or "").strip()
    if raw_text.startswith("{") or raw_text.startswith("["):
        try:
            parsed_json = json.loads(raw_text)
            if isinstance(parsed_json, dict):
                return parsed_json
        except json.JSONDecodeError:
            pass
    return None


def _build_tool_call(name: str, arguments: dict[str, object], index: int) -> dict[str, object]:
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "index": index,
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
        },
    }


def _parse_tool_call_element(
    element: ET.Element,
    allowed_tool_names: set[str] | None,
    index: int,
) -> dict[str, object] | None:
    if _local_name(element.tag) not in {"invoke", "tool_call", "ml_tool_call", "tool"}:
        return None

    tool_name = _extract_tool_name(element)
    if not tool_name:
        return None
    if not _is_allowed_tool_name(tool_name, allowed_tool_names):
        return None

    arguments = _extract_arguments(element)
    if arguments is None:
        return None

    return _build_tool_call(tool_name, arguments, index)


def _extract_malformed_tool_call_from_root(
    root: ET.Element,
    allowed_tool_names: set[str] | None,
    index: int,
) -> dict[str, object] | None:
    root_name = _local_name(root.tag)
    if root_name not in {"tool_calls", "ml_tool_calls"}:
        return None

    tool_name = _extract_tool_name(root)
    if not tool_name:
        return None
    if not _is_allowed_tool_name(tool_name, allowed_tool_names):
        return None

    for tag_name in ("ml_parameters", "parameters"):
        parameters_element = root.find(tag_name)
        if parameters_element is not None:
            parsed = _xml_value_to_object(parameters_element)
            arguments = parsed if isinstance(parsed, dict) else {"value": parsed}
            return _build_tool_call(tool_name, arguments, index)

    names = [match.group(1).strip() for match in PARAM_NAME_TAG_PATTERN.finditer(ET.tostring(root, encoding="unicode"))]
    values = [match.group(1).strip() for match in PARAM_VALUE_TAG_PATTERN.finditer(ET.tostring(root, encoding="unicode"))]
    if names and values and len(names) == len(values):
        arguments = {
            key: _coerce_leaf_value(value)
            for key, value in zip(names, values, strict=False)
            if key
        }
        return _build_tool_call(tool_name, arguments, index)
    if names and not values:
        return None

    direct_pairs: dict[str, object] = {}
    children = [child for child in list(root) if isinstance(child.tag, str)]
    for child in children:
        key = _local_name(child.tag)
        if key in {"tool_name", "ml_tool_name", "tool_call", "ml_tool_call"}:
            continue
        if key in {"param_name", "param_value"}:
            continue
        direct_pairs[key] = _xml_value_to_object(child)
    if direct_pairs:
        return _build_tool_call(tool_name, direct_pairs, index)
    return None


def _parse_xml_block(
    block: str,
    allowed_tool_names: set[str] | None,
    start_index: int,
) -> tuple[list[dict[str, object]], tuple[int, int] | None]:
    try:
        root = ET.fromstring(_normalize_dsml_to_xml(block))
    except ET.ParseError:
        normalized = _normalize_dsml_to_xml(block)
        for suffix in ("</invoke></tool_calls>", "</parameter></invoke></tool_calls>", "</tool_calls>"):
            try:
                root = ET.fromstring(normalized + suffix)
                return _parse_root_tool_calls(root, block, allowed_tool_names, start_index)
            except ET.ParseError:
                continue
        loose_calls = _parse_loose_tool_calls(block, allowed_tool_names)
        if loose_calls:
            for index, tool_call in enumerate(loose_calls):
                tool_call["index"] = index
            return loose_calls, (start_index, start_index + len(block))
        _logger.debug("DSML 工具块解析失败 block_len=%s", len(block))
        return [], None

    root_name = _local_name(root.tag)
    if root_name not in {"tool_calls", "ml_tool_calls", "tool_call", "ml_tool_call", "tool", "invoke"}:
        return _parse_loose_fallback(block, allowed_tool_names, start_index)
    return _parse_root_tool_calls(root, block, allowed_tool_names, start_index)


def _parse_root_tool_calls(
    root: ET.Element,
    block: str,
    allowed_tool_names: set[str] | None,
    start_index: int,
) -> tuple[list[dict[str, object]], tuple[int, int] | None]:
    root_name = _local_name(root.tag)
    if root_name in {"tool_calls", "ml_tool_calls"}:
        candidates = [
            child
            for child in root.iter()
            if isinstance(child.tag, str) and _local_name(child.tag) in {"invoke", "tool_call", "ml_tool_call"}
        ]
    elif root_name in {"tool_call", "ml_tool_call", "tool", "invoke"}:
        candidates = [root]
    else:
        candidates = []

    tool_calls: list[dict[str, object]] = []
    for candidate in candidates:
        parsed = _parse_tool_call_element(candidate, allowed_tool_names, len(tool_calls))
        if parsed is not None:
            tool_calls.append(parsed)

    if not tool_calls:
        malformed = _extract_malformed_tool_call_from_root(root, allowed_tool_names, 0)
        if malformed is not None:
            tool_calls.append(malformed)

    if not tool_calls:
        return _parse_loose_fallback(block, allowed_tool_names, start_index)
    return tool_calls, (start_index, start_index + len(block))


def _parse_loose_fallback(
    block: str,
    allowed_tool_names: set[str] | None,
    start_index: int,
) -> tuple[list[dict[str, object]], tuple[int, int] | None]:
    loose_calls = _parse_loose_tool_calls(block, allowed_tool_names)
    if not loose_calls:
        return [], None
    return loose_calls, (start_index, start_index + len(block))


def _clean_param_raw(raw: str) -> str:
    text = re.sub(r"</[^>]*>\s*$", "", raw.strip()).strip()
    text = re.sub(r"</[^>]*>", "", text).strip()
    if text.startswith("<![CDATA[") and text.endswith("]]>"):
        text = text[9:-3]
    elif text.startswith("<![CDATA["):
        text = text[9:]
    text = re.sub(r"\]\]\s*>?$", "", text).strip()
    return text


def _parse_loose_tool_calls(block: str, allowed_tool_names: set[str] | None) -> list[dict[str, object]]:
    # Candidate tool names: prefer declared tool names seen in name="..." attrs
    # (or anywhere in the opening header when attributes got garbled).
    first_param = re.search(r"<[^<>\s]*parameter\b", block, re.IGNORECASE)
    header = block[:first_param.start()] if first_param else block
    param_region = block[first_param.start():] if first_param else block

    tool_name = ""
    quoted_names = LOOSE_NAME_PATTERN.findall(header)
    for candidate in quoted_names:
        candidate = candidate.strip()
        if _is_allowed_tool_name(candidate, allowed_tool_names):
            tool_name = candidate
            break
    if not tool_name and allowed_tool_names:
        for candidate in sorted(allowed_tool_names, key=len, reverse=True):
            if candidate and candidate in header:
                tool_name = candidate
                break
    if not tool_name and allowed_tool_names is None and quoted_names:
        candidate = quoted_names[0].strip()
        if _is_allowed_tool_name(candidate, allowed_tool_names):
            tool_name = candidate
    if not tool_name:
        return []

    arguments: dict[str, object] = {}
    param_open = re.compile(r"<[^<>\s]*parameter\b[^>]*>", re.IGNORECASE)
    matches = list(param_open.finditer(param_region))
    for idx, m in enumerate(matches):
        tag_text = m.group(0)
        name_m = re.search(r"\bname\s*=\s*[\"']([^\"']+)[\"']", tag_text, re.IGNORECASE)
        if not name_m:
            continue
        key = name_m.group(1).strip()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(param_region)
        value_raw = _clean_param_raw(param_region[m.end():end])
        _append_value(arguments, key, _coerce_leaf_value(value_raw))

    if not arguments:
        # Last resort: JSON object embedded inside the block.
        json_m = re.search(r"\{[^{}]*\}", block, re.DOTALL)
        if json_m:
            try:
                parsed = json.loads(json_m.group(0))
                if isinstance(parsed, dict):
                    arguments = parsed
            except json.JSONDecodeError:
                pass
    return [_build_tool_call(tool_name, arguments, 0)]


def _mask_code_fences(text: str) -> str:
    masked = list(text)
    for match in CODE_FENCE_PATTERN.finditer(text):
        for index in range(match.start(), match.end()):
            masked[index] = " "
    return "".join(masked)


def _find_matching_block(
    masked_text: str,
    start_match: re.Match[str],
    *,
    allow_trailing_close: bool = False,
) -> tuple[int, int] | None:
    tag_name = start_match.group("tag").lower()
    if tag_name.startswith("|dsml|") or tag_name.startswith("dsml|"):
        # Malformed DSML sometimes repeats or truncates closing tags. Accept
        # any DSML tool_calls close; if absent, fall back to the last closing
        # invoke/parameter tag when finalizing (or a single complete invoke
        # during streaming so tool calls execute without waiting forever).
        closing_match = DSML_TOOL_CALLS_CLOSE_PATTERN.search(masked_text, start_match.end())
        if closing_match is not None:
            return start_match.start(), closing_match.end()
        last_invoke_close = None
        for m in re.finditer(r"</(?:\|?dsml\|)?invoke\s*\|?\s*>", masked_text[start_match.end():], re.IGNORECASE):
            last_invoke_close = m
        if last_invoke_close is not None:
            invoke_end = start_match.end() + last_invoke_close.end()
            return start_match.start(), invoke_end
        return None
    else:
        closing_pattern = re.compile(rf"</{re.escape(tag_name)}\s*>", re.IGNORECASE)
    closing_match = closing_pattern.search(masked_text, start_match.end())
    if closing_match is None:
        return None
    return start_match.start(), closing_match.end()


def _extract_tool_blocks(
    text: str,
    allowed_tool_names: set[str] | None,
    *,
    allow_trailing_close: bool = False,
) -> tuple[list[tuple[int, int]], list[dict[str, object]]]:
    masked_text = _mask_code_fences(text)
    spans: list[tuple[int, int]] = []
    tool_calls: list[dict[str, object]] = []
    cursor = 0

    while cursor < len(masked_text):
        match = START_TAG_PATTERN.search(masked_text, cursor)
        if match is None:
            break
        span = _find_matching_block(masked_text, match, allow_trailing_close=allow_trailing_close)
        if span is None:
            # At end-of-stream, try recovering an unclosed tool block rather
            # than dropping it silently.
            if allow_trailing_close:
                tail_calls = _parse_loose_tool_calls(text[match.start():], allowed_tool_names)
                if tail_calls:
                    for offset, tool_call in enumerate(tail_calls, start=len(tool_calls)):
                        tool_call["index"] = offset
                    tool_calls.extend(tail_calls)
                    spans.append((match.start(), len(text)))
                    break
            break

        start, end = span
        block_calls, parsed_span = _parse_xml_block(text[start:end], allowed_tool_names, start)
        if parsed_span is not None and block_calls:
            for offset, tool_call in enumerate(block_calls, start=len(tool_calls)):
                tool_call["index"] = offset
            spans.append(parsed_span)
            tool_calls.extend(block_calls)
            cursor = end
            continue
        tag_lower = match.group("tag").lower()
        if "tool" in tag_lower or "invoke" in tag_lower:
            _logger.debug(
                "检测到工具调用块但解析失败, 块已从可见文本移除但未产出 tool_calls. tag=%s block_len=%s",
                match.group("tag"), end - start,
            )
            spans.append((start, end))
            cursor = end
            continue

        cursor = match.end()

    return spans, tool_calls


def _remove_spans(text: str, spans: list[tuple[int, int]], *, trim_outer_whitespace: bool = True) -> str:
    # Always strip stray DSML closing tags (e.g. outer </tool_calls> after a
    # block was already matched up to </invoke>).
    cleaned_input = re.sub(
        r"</(?:\|?dsml\|)(?:tool_?calls|invoke)\s*\|?\s*>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    if not spans:
        cleaned = TOOL_RESULT_PATTERN.sub("", cleaned_input)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip() if trim_outer_whitespace else cleaned

    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        if start < cursor:
            continue
        parts.append(cleaned_input[cursor:start])
        cursor = end
    parts.append(cleaned_input[cursor:])
    cleaned = "".join(parts)
    cleaned = TOOL_RESULT_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip() if trim_outer_whitespace else cleaned


def _find_unmatched_fence_start(text: str) -> int | None:
    last_open = None
    cursor = 0
    while True:
        index = text.find("```", cursor)
        if index == -1:
            break
        if last_open is None:
            last_open = index
        else:
            last_open = None
        cursor = index + 3
    return last_open


def _find_incomplete_block_start(text: str, *, allow_trailing_close: bool = False) -> int | None:
    masked_text = _mask_code_fences(text)
    cursor = 0
    while cursor < len(masked_text):
        match = START_TAG_PATTERN.search(masked_text, cursor)
        if match is None:
            break
        span = _find_matching_block(masked_text, match, allow_trailing_close=allow_trailing_close)
        if span is None:
            return match.start()
        cursor = span[1]
    return None


def _find_partial_tag_start(text: str) -> int | None:
    lowered_text = text.lower()
    lt = lowered_text.rfind("<")
    if lt != -1 and ">" not in lowered_text[lt:]:
        raw_frag = lowered_text[lt:]
        frag = raw_frag[1:].lstrip("/|")
        if ">" not in raw_frag and len(raw_frag) <= 300 and (
            ("dsml" in frag and len(frag) < 300)
            or frag.startswith("tool")
            or frag.startswith("ml_")
            or frag.startswith("invoke")
            or frag.startswith("parameter")
            or "dsml".startswith(frag[:4])
        ):
            return lt
    for hint in TAG_NAME_HINTS:
        lowered_hint = hint.lower()
        max_overlap = min(len(hint), len(text))
        for size in range(max_overlap, 0, -1):
            if lowered_text.endswith(lowered_hint[:size]):
                return len(text) - size
    return None


def _looks_like_tool_markup_fragment(text: str) -> bool:
    stripped = text.strip()
    lowered = stripped.lower()
    if not stripped:
        return False
    if "dsml" in lowered[:40] or "<invoke" in lowered[:40]:
        return True
    if stripped.startswith("<ml_") or stripped.startswith("</ml_"):
        return True
    if stripped.startswith("<tool_") or stripped.startswith("</tool_"):
        return True
    if stripped.startswith("<invoke") or stripped.startswith("</invoke"):
        return True
    if stripped.startswith("<parameter") or stripped.startswith("</parameter"):
        return True
    if stripped.startswith("<m") and any(token in stripped for token in ("ml_", "tool_", "tool_calls", "tool_result")):
        return True
    return False


def _split_stream_text(
    text: str,
    allowed_tool_names: set[str] | None,
    final: bool,
) -> tuple[str, str, list[dict[str, object]]]:
    partial_json_hold = _find_partial_json_tool_start(text) if (not final and allowed_tool_names) else None
    hold_from_candidates = [
        index
        for index in (_find_unmatched_fence_start(text), _find_incomplete_block_start(text, allow_trailing_close=final))
        if index is not None
    ] + ([partial_json_hold] if partial_json_hold is not None else [])

    if not final:
        partial_start = _find_partial_tag_start(text)
        if partial_start is not None:
            hold_from_candidates.append(partial_start)

    if final:
        safe_end = min(hold_from_candidates) if hold_from_candidates else len(text)
    elif hold_from_candidates:
        safe_end = min(hold_from_candidates)
    else:
        safe_end = len(text)

    processable = text[:safe_end]
    remainder = text[safe_end:]
    spans, tool_calls = _extract_tool_blocks(processable, allowed_tool_names, allow_trailing_close=final)
    # Drop orphan DSML closing tags left after an invoke-level block match.
    processable_for_clean = re.sub(
        r"</(?:\|?dsml\|)?(?:tool_?calls|invoke)\s*\|?\s*>",
        "",
        _remove_spans(processable, spans, trim_outer_whitespace=final),
        flags=re.IGNORECASE,
    ) if spans else _remove_spans(processable, spans, trim_outer_whitespace=final)
    if allowed_tool_names and processable_for_clean.strip():
        json_clean, json_calls = parse_json_tool_calls_from_text(
            processable_for_clean,
            allowed_tool_names,
        )
        if json_calls:
            processable_for_clean = json_clean
            tool_calls = list(tool_calls) + json_calls
    return processable_for_clean, remainder, tool_calls


def _find_partial_json_tool_start(text: str) -> int | None:
    """Hold an unfinished trailing JSON object that looks like a tool call."""
    stripped = text.rstrip()
    if not stripped:
        return None
    # Check fenced ```json prefix still open
    fence_open = _find_unmatched_fence_start(text)
    start_search = fence_open + 3 if fence_open is not None else 0
    brace = stripped.rfind("{")
    if brace == -1 or brace < start_search:
        return None
    tail = stripped[brace:]
    # Only hold if the trailing `{` is inside the outermost open brace (no closing `}` after it).
    if "}" in text[brace:]:
        return None
    # Quick filter: looks like the beginning of a tool-call JSON object
    lowered = tail[:120].lower().replace(" ", "")
    if not (
        lowered.startswith('{"name"')
        or lowered.startswith('{"tool_calls"')
        or lowered.startswith('{"type":"function"')
        or lowered in ('{', '{"', '{"n', '{"t', '{"f')
        or lowered.startswith("{\\")
    ):
        return None
    return brace


def parse_tool_calls_from_text(text: str, allowed_tool_names: set[str] | None = None) -> tuple[str, list[dict[str, object]]]:
    if not text:
        return "", []
    spans, tool_calls = _extract_tool_blocks(text, allowed_tool_names, allow_trailing_close=True)
    clean = _remove_spans(text, spans)
    if tool_calls:
        return clean, tool_calls
    # Fallback: models that cannot emit DSML reliably often emit JSON objects or
    # ```json blocks with {"name": "...", "arguments": {...}}.
    json_clean, json_calls = parse_json_tool_calls_from_text(text, allowed_tool_names)
    if json_calls:
        return json_clean, json_calls
    return clean, tool_calls


PLACEHOLDER_ARG_VALUES = {
    "...",
    "<command>",
    "<cmd>",
    "<path>",
    "<value>",
    "command_here",
    "todo",
}

JSON_FENCE_PATTERN = re.compile(r"```(?:json|JSON)?\s*\n?([\s\S]*?)```")


def _normalize_json_arguments(value: object) -> dict[str, object] | None:
    parsed = value
    if isinstance(parsed, str):
        text = parsed.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
            text = re.sub(r"```\s*$", "", text).strip()
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        return None
    if parsed and all(
        isinstance(v, str) and v.strip().lower() in PLACEHOLDER_ARG_VALUES
        for v in parsed.values()
    ):
        return None
    return parsed


def _json_candidate_calls(obj: object, allowed_tool_names: set[str] | None) -> list[dict[str, object]]:
    items: list[object] = []
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        inner = obj.get("tool_calls")
        if isinstance(inner, list):
            items = inner
        elif isinstance(inner, dict):
            items = [inner]
        else:
            items = [obj]
    calls: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else None
        raw_name = (
            (fn or {}).get("name")
            or item.get("name")
            or (item.get("tool") if isinstance(item.get("tool"), str) else None)
        )
        name = str(raw_name or "").strip()
        if not name or not _is_allowed_tool_name(name, allowed_tool_names):
            continue
        if allowed_tool_names is None and name in BLOCKED_NATIVE_TOOL_NAMES:
            continue
        raw_args = (fn or {}).get("arguments")
        if raw_args is None:
            raw_args = item.get("arguments")
        if raw_args is None:
            raw_args = item.get("parameters", item.get("params"))
        args = _normalize_json_arguments(raw_args)
        if args is None:
            continue
        calls.append(_build_tool_call(name, args, len(calls)))
    return calls


def _scan_balanced_json_objects(text: str) -> list[tuple[int, int, object]]:
    """Find top-level balanced JSON objects/arrays (string-aware)."""
    results: list[tuple[int, int, object]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] not in "{[":
            i += 1
            continue
        depth = 0
        in_str = False
        escape = False
        j = i
        while j < n:
            ch = text[j]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    depth += 1
                elif ch in "}]":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
            j += 1
        if depth == 0 and j <= n:
            try:
                obj = json.loads(text[i:j])
                results.append((i, j, obj))
            except json.JSONDecodeError:
                pass
            i = j
        else:
            i += 1
    return results


def _looks_like_tool_json(obj: object) -> bool:
    if isinstance(obj, list):
        return bool(obj) and all(isinstance(x, dict) and ("name" in x or "function" in x or "tool_calls" in x) for x in obj)
    if not isinstance(obj, dict):
        return False
    if "tool_calls" in obj:
        return True
    if isinstance(obj.get("function"), dict):
        return True
    if ("name" in obj or "tool" in obj) and any(k in obj for k in ("arguments", "parameters", "params")):
        return True
    return False


def parse_json_tool_calls_from_text(
    text: str,
    allowed_tool_names: set[str] | None = None,
) -> tuple[str, list[dict[str, object]]]:
    if not text or not allowed_tool_names:
        return text, []

    # 1. Explicit tool markup containing JSON (e.g. <tool_call>{"name":...}</tool_call>)
    for m in re.finditer(r"<tool_call\b[^>]*>([\s\S]*?)</tool_call\s*>", text, re.IGNORECASE):
        inner = m.group(1).strip()
        try:
            obj = json.loads(inner)
        except json.JSONDecodeError:
            obj = None
        if obj is not None:
            calls = _json_candidate_calls(obj, allowed_tool_names)
            if calls:
                return _remove_spans(text, [(m.start(), m.end())]), calls

    # 2. Fenced JSON blocks containing tool calls
    for m in JSON_FENCE_PATTERN.finditer(text):
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            continue
        if not _looks_like_tool_json(obj):
            continue
        calls = _json_candidate_calls(obj, allowed_tool_names)
        if calls:
            clean = _remove_spans(text, [(m.start(), m.end())])
            return clean, calls

    # 3. Bare JSON objects (only when the whole response or a standalone block is a tool call,
    #    or an object explicitly uses tool_calls / function wrapper so prose is not mistaken).
    for start, end, obj in _scan_balanced_json_objects(text):
        if not _looks_like_tool_json(obj):
            continue
        is_wrapped = isinstance(obj, dict) and ("tool_calls" in obj or isinstance(obj.get("function"), dict) or "type" in obj)
        surrounding = (text[:start] + text[end:]).strip()
        # Avoid stealing a small inline example out of a normal explanation unless wrapped.
        if surrounding and not is_wrapped:
            # Allow leading/trailing brief markdown punctuation only.
            if not re.fullmatch(r"[\s`*_：:\-—]*", surrounding):
                continue
        calls = _json_candidate_calls(obj, allowed_tool_names)
        if calls:
            clean = _remove_spans(text, [(start, end)])
            return clean, calls

    return text, []


@dataclass
class StreamingToolParser:
    pending_text: str = ""
    tool_calls: list[dict[str, object]] = field(default_factory=list)
    allowed_tool_names: set[str] | None = None

    def consume(self, chunk: str) -> str:
        if not chunk:
            return ""
        self.pending_text += chunk
        visible, remainder, parsed_calls = _split_stream_text(
            self.pending_text,
            allowed_tool_names=self.allowed_tool_names,
            final=False,
        )
        self.pending_text = remainder
        self.tool_calls.extend(parsed_calls)
        return visible

    def flush(self) -> tuple[str, list[dict[str, object]]]:
        visible, remainder, parsed_calls = _split_stream_text(
            self.pending_text,
            allowed_tool_names=self.allowed_tool_names,
            final=True,
        )
        self.pending_text = ""
        self.tool_calls.extend(parsed_calls)
        tail = ""
        if remainder:
            if not _looks_like_tool_markup_fragment(remainder):
                tail = remainder
            else:
                # Malformed tool markup that could not be parsed: never swallow
                # it silently (empty text + stop makes clients end their turn).
                _, loose_calls = parse_tool_calls_from_text(
                    remainder,
                    allowed_tool_names=self.allowed_tool_names,
                )
                if loose_calls:
                    for tc in loose_calls:
                        tc["index"] = len(self.tool_calls)
                        self.tool_calls.append(tc)
                else:
                    tail = remainder
        out = (visible + ("\n" if visible and tail else "") + tail).strip()
        return out, self.tool_calls
