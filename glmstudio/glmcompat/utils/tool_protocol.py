from __future__ import annotations

import json
import re


NATIVE_IMAGE_TOOL_NAMES = {"edit_image", "generate_image", "cogview", "image_gen"}
BLOCKED_NATIVE_TOOL_NAMES = {
    *NATIVE_IMAGE_TOOL_NAMES,
    "open",
    "open_url",
    "open_ul",
    "browser.open",
    "web.run",
    "web.open",
    "web.search",
    "web_search",
    "browse",
    "open_link",
    "execute_sandbox_code",
    "sandbox_code",
}

IMAGE_TAG_RE = re.compile(r"<image\b[^>]*>", re.IGNORECASE)
IMAGE_PATH_ATTR_RE = re.compile(r"\bpath\s*=\s*[\"']([^\"'\r\n]+)[\"']", re.IGNORECASE)


def extract_local_image_paths(content: object) -> set[str]:
    """Local file paths referenced by <image path="..."> tags in user text."""
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list):
        texts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
    else:
        return set()
    paths: set[str] = set()
    for text in texts:
        for tag in IMAGE_TAG_RE.findall(text):
            if tag.startswith("</"):
                continue
            match = IMAGE_PATH_ATTR_RE.search(tag)
            if match and re.match(r"^(?:/(?!/)|[a-zA-Z]:[\\/])", match.group(1).strip()):
                paths.add(match.group(1).strip())
    return paths


def strip_local_image_path_hints(content: object, paths: set[str]) -> object:
    """Remove <image path=...> tags/paths once pixel attachments are dropped.

    Otherwise the model tries to open an unreachable client filesystem path with
    platform sandbox/browser tools.
    """
    if not paths:
        return content
    if isinstance(content, str):
        text = IMAGE_TAG_RE.sub(lambda m: "" if _tag_matches(m.group(0), paths) else m.group(0), content)
        for path in paths:
            text = text.replace(path, "[image attachment omitted]")
        return text
    if isinstance(content, list):
        updated: list[object] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                new_text = strip_local_image_path_hints(str(item.get("text", "")), paths)
                if str(new_text).strip():
                    updated.append({**item, "text": new_text})
            else:
                updated.append(item)
        return updated
    return content


def _tag_matches(tag: str, paths: set[str]) -> bool:
    match = IMAGE_PATH_ATTR_RE.search(tag)
    return bool(match and match.group(1).strip() in paths)
SERVER_SIDE_TOOL_NAMES: set[str] = set()

CANONICAL_TOOL_CALL_EXAMPLE = "\n".join(
    [
        "<|DSML|tool_calls>",
        '  <|DSML|invoke name="TOOL_NAME">',
        '    <|DSML|parameter name="actual_parameter_name"><![CDATA[value]]></|DSML|parameter>',
        "  </|DSML|invoke>",
        "</|DSML|tool_calls>",
    ]
)


def safe_json_dumps(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def normalize_tool_name(name: object) -> str:
    return str(name).strip()


def filter_tools(tools: list[dict[str, object]] | None, blocked_tool_names: set[str]) -> list[dict[str, object]] | None:
    if not tools:
        return None

    filtered_tools: list[dict[str, object]] = []
    for tool in tools:
        fn = tool.get("function", {})
        tool_name = normalize_tool_name(fn.get("name", ""))  # type: ignore[union-attr]
        if not tool_name or tool_name in blocked_tool_names:
            continue
        filtered_tools.append(tool)

    return filtered_tools or None


def _xml_escape_text(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def _xml_wrap_scalar(value: object) -> str:
    if isinstance(value, str):
        return f"<![CDATA[{value.replace(']]>', ']]]]><![CDATA[>')}]]>"
    return safe_json_dumps(value)


def _safe_parameter_name(value: object) -> str:
    return re.sub(r"[^a-zA-Z0-9_.:-]", "_", str(value).strip()) or "value"


def _dsml_parameters_from_object(payload: object) -> str:
    if isinstance(payload, dict):
        parts: list[str] = []
        for key, value in payload.items():
            name = _xml_escape_text(_safe_parameter_name(key))
            parts.append(f'<|DSML|parameter name="{name}">{_dsml_parameters_from_object(value)}</|DSML|parameter>')
        return "".join(parts)
    if isinstance(payload, list):
        return "".join(f"<item>{_dsml_parameters_from_object(item)}</item>" for item in payload)
    return _xml_wrap_scalar(payload)


def serialize_tool_call_block(name: str, arguments: object) -> str:
    parsed_arguments = arguments
    if isinstance(arguments, str):
        try:
            parsed_arguments = json.loads(arguments)
        except json.JSONDecodeError:
            parsed_arguments = {"raw": arguments}
    if not isinstance(parsed_arguments, dict):
        parsed_arguments = {"value": parsed_arguments}
    return (
        "<|DSML|tool_calls>\n"
        f'  <|DSML|invoke name="{_xml_escape_text(name)}">\n'
        f"    {_dsml_parameters_from_object(parsed_arguments)}\n"
        "  </|DSML|invoke>\n"
        "</|DSML|tool_calls>"
    )


def serialize_tool_result_block(tool_call_id: object, tool_name: str, content: str) -> str:
    safe_content = content.replace("]]>", "]]]]><![CDATA[>")
    return (
        f'<|DSML|tool_result call_id="{_xml_escape_text(str(tool_call_id or "unknown"))}" '
        f'name="{_xml_escape_text(tool_name)}"><content><![CDATA[{safe_content}]]></content></|DSML|tool_result>'
    )


def build_tool_call_instructions(
    tool_names: list[str],
    server_side_tool_names: set[str] | None = None,
    tool_choice_policy: dict[str, object] | None = None,
) -> str:
    server_side_tool_names = server_side_tool_names or set()
    xml_tools = [name for name in tool_names if name not in server_side_tool_names]
    server_tools = [name for name in tool_names if name in server_side_tool_names]

    available_xml_names = ", ".join(f"`{name}`" for name in xml_tools) or "`(none)`"
    available_server_names = ", ".join(f"`{name}`" for name in server_tools) or "`(none)`"

    policy = tool_choice_policy or {"mode": "auto", "tool_name": None}
    mode = str(policy.get("mode", "auto"))
    specific_name = str(policy.get("tool_name", "") or "")
    lines = [
        "# TOOL USE PROTOCOL",
        f"Your only executable tools in this environment are: {available_xml_names}" + (
            f" and {available_server_names} (server-side)" if server_tools else ""
        ) + ".",
        "Platform built-in browser/URL, image-editing/generation, and sandbox/code-execution tools are disabled here; never invoke them.",
        "All file reading, command execution, web access, and URL fetching must be done by emitting a tool call to one of the declared tools above.",
        "When you want to act, emit the tool call immediately in your assistant response. Do not narrate plans to try or switch tools.",
        "Tool results arrive in subsequent tool_result messages from the client; never claim a tool failed unless a tool_result message says so.",
    ]

    if server_tools:
        lines.extend(
            [
                "",
                f"Server-side native tools (executed by backend automatically): {available_server_names}.",
                "When you need to call a server-side native tool, output a single structured JSON block with type 'tool_calls' in the assistant content.",
                'Format: {"type":"tool_calls","tool_calls":{"id":"call_<random_hex>","name":"TOOL_NAME","arguments":"<JSON_STRING>"}}',
                "The arguments field must be a JSON string (not a raw object). The server will intercept this block, execute the tool, and inject the result back into the stream as a tool message.",
                "Do not wrap server-side tool calls in DSML. Do not mix prose and the tool_calls JSON block in the same response.",
            ]
        )

    if xml_tools:
        lines.extend(
            [
                "",
                f"DSML tools (parsed by this server): {available_xml_names}.",
                "Only these DSML tools are available. Use their exact names and exact parameter fields from the schemas.",
                "If a DSML tool is needed, output one executable DSML block in the final assistant text channel (not inside reasoning). Do not mix explanatory prose with the tool call block.",
                "Use the DSML format below exactly.",
                CANONICAL_TOOL_CALL_EXAMPLE,
                "The server will parse this DSML block back into standard OpenAI tool_calls.",
                "Parameter rules:",
                "- The root executable block must be <|DSML|tool_calls> and each call must be a <|DSML|invoke name=\"...\"> child.",
                "- Each argument must be a <|DSML|parameter name=\"...\"> child of the invoke.",
                "- Parameter names are case-sensitive and must exactly match the schema. For example, use `filePath` only when the schema says `filePath`; never change it to `filepath`, `file_path`, or `FilePath`.",
                "- Encode nested objects with nested <|DSML|parameter name=\"...\"> tags.",
                "- Use repeated <item> tags to represent arrays.",
                "- JSON literals are allowed as parameter values when the schema expects an object, array, number, boolean, or null.",
                "- Prefer <![CDATA[...]]> for arbitrary strings.",
            ]
        )

    lines.extend(
        [
            "",
            "Rules:",
            "- Do not invent tool names outside the declared list.",
            "- Use only the declared client tools, not platform built-ins.",
            "- To fetch a URL or search the web, pass the URL or query as a parameter of a declared shell/file/code tool (for example via curl or python) only if such a tool is declared; otherwise state briefly that the capability is unavailable.",
            "- If you decide to call a tool, emit the call directly instead of describing what you will try.",
            "- Never output tool-call display text such as `⚙ tool_name [...]`; output only the executable DSML block.",
            "- After receiving a tool result, answer the user directly from the result and do not repeat the earlier tool-call decision process.",
            "- Do not mix normal explanation text with executable DSML.",
            "- Put multiple DSML invokes inside one <|DSML|tool_calls> root when you truly need multiple calls in one turn.",
            "- After a <|DSML|tool_result ...> block, continue from that result and call another tool only when necessary.",
            '- JSON fallback is also accepted by this server if DSML is inconvenient: output only {"name":"TOOL_NAME","arguments":{"param":"value"}} (a JSON object or a ```json fenced block) with a declared tool name.',
        ]
    )
    if mode == "none":
        lines.extend(
            [
                "Tool choice policy: none.",
                "Do not emit any executable tool markup. Answer with normal text only.",
            ]
        )
    elif mode == "required":
        lines.extend(
            [
                "Tool choice policy: required.",
                "You must call at least one tool before giving a final answer.",
            ]
        )
    elif mode == "specific" and specific_name:
        lines.extend(
            [
                "Tool choice policy: specific function.",
                f"You must call exactly `{specific_name}` before giving a final answer.",
                f"Do not call any tool other than `{specific_name}`.",
            ]
        )
    return "\n".join(lines)


def build_tool_call_reminder(
    tool_names: list[str],
    tool_choice_policy: dict[str, object] | None = None,
) -> str:
    policy = tool_choice_policy or {"mode": "auto", "tool_name": None}
    mode = str(policy.get("mode", "auto"))
    specific_name = str(policy.get("tool_name", "") or "")
    names = ", ".join(tool_names)
    lines = [
        "# EXECUTE NOW (CLIENT TOOL CALL REMINDER)",
        f"Declared client tools: {names}. Only calls to these exact names are executed by the client.",
        "If the task needs file inspection, shell commands, code execution, or reading a link, emit one DSML tool call NOW as your entire response:",
        CANONICAL_TOOL_CALL_EXAMPLE,
    ]
    if mode == "required":
        lines.append("You must emit at least one DSML tool call in this response.")
    elif mode == "specific" and specific_name:
        lines.append(f"Emit a DSML tool call to `{specific_name}` in this response.")
    else:
        lines.append("Do not write a text plan or commentary about calling tools; emit the DSML block directly.")
    return "\n".join(lines)


def tools_to_prompt(
    tools: list[dict[str, object]],
    blocked_tool_names: set[str] | None = None,
    tool_choice_policy: dict[str, object] | None = None,
    server_side_tool_names: set[str] | None = None,
) -> str:
    tool_names: list[str] = []
    tool_schemas: list[str] = []
    for tool in tools:
        fn = tool.get("function", {})
        name = str(fn.get("name", "unknown"))  # type: ignore[union-attr]
        description = str(fn.get("description", "") or "")  # type: ignore[union-attr]
        parameters = fn.get("parameters", {})  # type: ignore[union-attr]
        if blocked_tool_names and name in blocked_tool_names:
            continue
        tool_names.append(name)
        tool_schemas.append(
            "\n".join(
                [
                    f"Tool: {name}",
                    f"Description: {description}",
                    f"Parameters: {safe_json_dumps(parameters) if isinstance(parameters, dict) else '{}'}",
                ]
            )
        )

    parts = [
        "# TOOL SCHEMAS",
        "Treat the following schema list as the authoritative tool contract for this request.",
        "",
        "\n\n".join(tool_schemas),
        "",
        build_tool_call_instructions(
            tool_names,
            server_side_tool_names=server_side_tool_names,
            tool_choice_policy=tool_choice_policy,
        ),
    ]
    return "\n".join(part for part in parts if part is not None).strip()
