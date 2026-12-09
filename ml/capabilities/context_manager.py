"""Extended context packing with priority truncation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextChunk:
    kind: str  # system | memory | rag | history | user
    text: str
    priority: int  # higher kept longer


PRIORITY = {
    "system": 100,
    "user": 90,
    "memory": 70,
    "rag": 60,
    "history": 40,
}


def pack_context(
    chunks: list[ContextChunk],
    *,
    max_chars: int = 8000,
) -> str:
    """Keep highest-priority chunks; truncate lowest first when over budget."""
    ordered = sorted(chunks, key=lambda c: c.priority, reverse=True)
    kept: list[ContextChunk] = []
    used = 0
    for chunk in ordered:
        text = chunk.text.strip()
        if not text:
            continue
        if used + len(text) + 2 <= max_chars:
            kept.append(chunk)
            used += len(text) + 2
        elif chunk.kind == "user" and not any(k.kind == "user" for k in kept):
            # always keep a truncated user turn
            remaining = max_chars - used - 2
            if remaining > 32:
                kept.append(ContextChunk(chunk.kind, text[:remaining], chunk.priority))
                used = max_chars
            break
    # restore narrative order: system, memory, rag, history, user
    kind_order = {"system": 0, "memory": 1, "rag": 2, "history": 3, "user": 4}
    kept.sort(key=lambda c: kind_order.get(c.kind, 5))
    return "\n\n".join(c.text.strip() for c in kept)


def chunk(kind: str, text: str, priority: int | None = None) -> ContextChunk:
    return ContextChunk(kind=kind, text=text, priority=PRIORITY.get(kind, priority or 50) if priority is None else priority)
