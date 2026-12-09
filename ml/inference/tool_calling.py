"""Structured tool-call parsing for Veyra-006 advanced chat.

Protocol (model text):
  <<<TOOL>>>{"name":"read_file","arguments":{"path":"README.md"}}<<<END_TOOL>>>

This module does not execute tools — it only extracts validated JSON calls.
Agent execution remains gated by AGENT_AUTONOMOUS_EXECUTION=False.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

TOOL_BLOCK_RE = re.compile(
    r"<<<TOOL>>>\s*(\{.*?\})\s*<<<END_TOOL>>>",
    re.DOTALL,
)

ALLOWED_TOOLS = frozenset({
    "read_file",
    "list_directory",
    "search_files",
    "run_tests",
    "retrieve_docs",
})


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw: str


def parse_tool_calls(text: str, *, allowed: frozenset[str] | None = None) -> list[ToolCall]:
    """Extract tool calls from model output. Invalid JSON blocks are skipped."""
    allow = allowed if allowed is not None else ALLOWED_TOOLS
    calls: list[ToolCall] = []
    for match in TOOL_BLOCK_RE.finditer(text):
        raw = match.group(1).strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        arguments = payload.get("arguments", {})
        if not isinstance(name, str) or name not in allow:
            continue
        if not isinstance(arguments, dict):
            continue
        calls.append(ToolCall(name=name, arguments=arguments, raw=raw))
    return calls


def strip_tool_blocks(text: str) -> str:
    return TOOL_BLOCK_RE.sub("", text).strip()


def format_tool_result(name: str, result: Any) -> str:
    """Format a tool result for re-injection into the chat context."""
    body = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return f"<<<TOOL_RESULT name=\"{name}\">>>\n{body}\n<<<END_TOOL_RESULT>>>"


def build_tool_system_preamble(tool_names: list[str] | None = None) -> str:
    names = tool_names or sorted(ALLOWED_TOOLS)
    catalog = ", ".join(names)
    return (
        "You may call tools using exactly this format:\n"
        '<<<TOOL>>>{"name":"<tool>","arguments":{...}}<<<END_TOOL>>>\n'
        f"Allowed tools: {catalog}.\n"
        "After tool results are provided, continue the answer in plain text."
    )
