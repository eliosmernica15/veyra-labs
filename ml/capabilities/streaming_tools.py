"""Streaming mid-flight tool-call protocol (SSE-friendly events)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Any, Iterator


TOOL_START = "<<<TOOL>>>"
TOOL_END = "<<<END_TOOL>>>"


@dataclass
class StreamEvent:
    type: str  # text_delta | tool_call | tool_result | done | error
    data: dict[str, Any]

    def to_sse(self) -> str:
        return f"event: {self.type}\ndata: {json.dumps(self.data)}\n\n"


_TOOL_RE = re.compile(
    re.escape(TOOL_START) + r"\s*(\{.*?\})\s*" + re.escape(TOOL_END),
    re.DOTALL,
)


def parse_stream_chunk(buffer: str) -> tuple[list[StreamEvent], str]:
    """Extract complete tool calls from a growing buffer; return events + remainder."""
    events: list[StreamEvent] = []
    pos = 0
    for m in _TOOL_RE.finditer(buffer):
        pre = buffer[pos:m.start()]
        if pre:
            events.append(StreamEvent("text_delta", {"text": pre}))
        try:
            payload = json.loads(m.group(1))
        except json.JSONDecodeError:
            events.append(StreamEvent("error", {"message": "invalid tool json", "raw": m.group(1)[:200]}))
            pos = m.end()
            continue
        events.append(StreamEvent("tool_call", payload if isinstance(payload, dict) else {"raw": payload}))
        pos = m.end()
    remainder = buffer[pos:]
    # if remainder has no partial tool start, emit as text and clear
    if TOOL_START not in remainder:
        if remainder:
            events.append(StreamEvent("text_delta", {"text": remainder}))
            remainder = ""
    return events, remainder


def iter_sse_from_text(text: str, *, chunk_size: int = 32) -> Iterator[str]:
    """Simulate streaming by chunking text through the parser."""
    buf = ""
    for i in range(0, len(text), chunk_size):
        buf += text[i : i + chunk_size]
        events, buf = parse_stream_chunk(buf)
        for ev in events:
            yield ev.to_sse()
    if buf:
        yield StreamEvent("text_delta", {"text": buf}).to_sse()
    yield StreamEvent("done", {"ok": True}).to_sse()


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return f"{TOOL_START}{json.dumps({'name': name, 'arguments': arguments})}{TOOL_END}"


def event_dict(ev: StreamEvent) -> dict[str, Any]:
    return asdict(ev)
