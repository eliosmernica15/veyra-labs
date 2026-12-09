"""In-process prompt/prefix cache for repeated system prompts."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    key: str
    value: Any
    created_at: float
    hits: int = 0


class PromptCache:
    def __init__(self, *, max_entries: int = 256, ttl_seconds: float = 3600.0):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, CacheEntry] = {}

    @staticmethod
    def make_key(*parts: str) -> str:
        blob = "\u0001".join(parts).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def get(self, key: str) -> Any | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        if time.time() - entry.created_at > self.ttl_seconds:
            self._store.pop(key, None)
            return None
        entry.hits += 1
        return entry.value

    def set(self, key: str, value: Any) -> None:
        if len(self._store) >= self.max_entries:
            # Evict least-hit oldest
            victim = min(self._store.values(), key=lambda e: (e.hits, e.created_at))
            self._store.pop(victim.key, None)
        self._store[key] = CacheEntry(key=key, value=value, created_at=time.time())

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._store),
            "total_hits": sum(entry.hits for entry in self._store.values()),
        }
