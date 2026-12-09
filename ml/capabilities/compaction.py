"""Conversation compaction for long-running agent sessions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

GenerateFn = Callable[[str], str]


@dataclass
class Message:
    role: str
    content: str


@dataclass
class CompactionResult:
    messages: list[Message]
    summary: str
    dropped: int
    kept_chars: int


def estimate_chars(messages: Sequence[Message]) -> int:
    return sum(len(m.content) for m in messages)


class ContextCompactor:
    def __init__(self, generate_fn: GenerateFn | None = None, *, max_chars: int = 12000):
        self.generate_fn = generate_fn
        self.max_chars = max_chars

    def compact(self, messages: Sequence[Message]) -> CompactionResult:
        msgs = list(messages)
        if estimate_chars(msgs) <= self.max_chars:
            return CompactionResult(messages=msgs, summary="", dropped=0, kept_chars=estimate_chars(msgs))

        # keep system + last few turns; summarize the middle
        system = [m for m in msgs if m.role == "system"][:1]
        tail = msgs[-6:]
        middle = [m for m in msgs if m not in system and m not in tail]
        middle_text = "\n".join(f"{m.role}: {m.content[:400]}" for m in middle)
        if self.generate_fn:
            summary = self.generate_fn(
                "Summarize this conversation middle for future turns; keep facts, goals, decisions.\n"
                f"{middle_text}\nSummary:"
            ).strip()
        else:
            # extractive fallback
            summary = " | ".join(m.content[:80] for m in middle[:8])

        compacted = system + [Message(role="system", content=f"[Compacted history] {summary}")] + tail
        # if still too long, truncate oldest non-system
        while estimate_chars(compacted) > self.max_chars and len(compacted) > 2:
            # drop earliest non-system after first
            for i in range(1, len(compacted)):
                if compacted[i].role != "system" or i > 1:
                    compacted.pop(i)
                    break
            else:
                break

        return CompactionResult(
            messages=compacted,
            summary=summary,
            dropped=len(middle),
            kept_chars=estimate_chars(compacted),
        )
