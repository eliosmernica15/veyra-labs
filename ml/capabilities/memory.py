"""Long-term memory: episodic events + semantic facts with consolidation."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any


@dataclass
class MemoryItem:
    memory_id: str
    kind: str  # episodic | semantic | preference
    content: str
    importance: float = 0.5
    created_at: float = field(default_factory=time.time)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class LongTermMemory:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._items: dict[str, MemoryItem] = {}
        if path and path.exists():
            self.load(path)

    def __len__(self) -> int:
        return len(self._items)

    def add(
        self,
        content: str,
        *,
        kind: str = "episodic",
        importance: float = 0.5,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem:
        item = MemoryItem(
            memory_id=uuid.uuid4().hex[:12],
            kind=kind,
            content=content.strip(),
            importance=max(0.0, min(1.0, importance)),
            tags=list(tags or []),
            metadata=dict(metadata or {}),
        )
        self._items[item.memory_id] = item
        return item

    def recall(self, query: str, *, top_k: int = 5, kind: str | None = None) -> list[MemoryItem]:
        tokens = set(query.casefold().split())
        scored: list[tuple[float, MemoryItem]] = []
        for item in self._items.values():
            if kind and item.kind != kind:
                continue
            hay = set(item.content.casefold().split()) | {t.casefold() for t in item.tags}
            overlap = len(tokens & hay) / max(len(tokens), 1)
            score = overlap * 0.7 + item.importance * 0.3
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def consolidate(self, *, min_importance: float = 0.6) -> list[MemoryItem]:
        """Promote high-importance episodic memories into semantic facts."""
        promoted: list[MemoryItem] = []
        for item in list(self._items.values()):
            if item.kind == "episodic" and item.importance >= min_importance:
                semantic = self.add(
                    item.content,
                    kind="semantic",
                    importance=min(1.0, item.importance + 0.1),
                    tags=sorted(set(item.tags + ["consolidated"])),
                    metadata={"from": item.memory_id},
                )
                promoted.append(semantic)
        return promoted

    def context_block(self, query: str, *, top_k: int = 5) -> str:
        items = self.recall(query, top_k=top_k)
        if not items:
            return ""
        lines = [f"- ({item.kind}) {item.content}" for item in items]
        return "Memory:\n" + "\n".join(lines)

    def save(self, path: Path | None = None) -> Path:
        target = path or self.path
        if target is None:
            raise ValueError("No memory path configured")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(item) for item in self._items.values()]
        target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self.path = target
        return target

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self._items = {}
        for row in data:
            item = MemoryItem(**row)
            self._items[item.memory_id] = item
        self.path = path
