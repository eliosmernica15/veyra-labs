#!/usr/bin/env python3
"""Six-Layer Memory Architecture for Veyra Intelligence Runtime (Phase 8).

Layers:
1. Immediate Conversation Memory (bounded rolling turn buffer)
2. Task Working Memory (active subgoals, scratchpad variables, tool outputs)
3. Episodic Project Memory (timestamped execution episodes & outcomes)
4. Semantic Knowledge Memory (verified domain facts with source provenance)
5. User Preference Memory (formatting, language, workflow preferences)
6. Execution Audit Memory (immutable append-only SHA-256 hash-chained log)

Supports inspection, pruning, deterministic compaction, provenance attribution, and SQLite persistence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional


MEMORY_LAYERS = (
    "immediate_conversation",
    "task_working",
    "episodic_project",
    "semantic_knowledge",
    "user_preference",
    "execution_audit",
)


@dataclass
class MemoryEntry:
    entry_id: str
    layer: str
    key: str
    content: Any
    provenance: str
    trusted: bool = True
    importance: float = 1.0
    created_at: float = field(default_factory=time.time)
    entry_hash: str = ""

    def __post_init__(self) -> None:
        if self.layer not in MEMORY_LAYERS:
            raise ValueError(f"Unknown memory layer: {self.layer}")
        if not self.entry_hash:
            canonical = json.dumps(
                {"id": self.entry_id, "layer": self.layer, "key": self.key, "content": self.content, "prov": self.provenance},
                sort_keys=True,
                default=str,
            )
            self.entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SixLayerMemorySystem:
    """Unified 6-layer memory subsystem with SQLite persistence, compaction, and hash-chained audit layer."""

    def __init__(self, db_path: Optional[Path] = None, max_conversation_turns: int = 32) -> None:
        self.db_path = Path(db_path) if db_path is not None else None
        self.max_conversation_turns = max_conversation_turns
        self._layers: Dict[str, List[MemoryEntry]] = {layer: [] for layer in MEMORY_LAYERS}
        self._audit_chain_tip: str = "0" * 64
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
            self._load_from_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    entry_id TEXT UNIQUE NOT NULL,
                    layer TEXT NOT NULL,
                    key TEXT NOT NULL,
                    content_json TEXT NOT NULL,
                    provenance TEXT NOT NULL,
                    trusted INTEGER NOT NULL,
                    importance REAL NOT NULL,
                    created_at REAL NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _load_from_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT entry_id, layer, key, content_json, provenance, trusted, importance, created_at, entry_hash "
                "FROM memory_entries ORDER BY seq ASC"
            ).fetchall()
        for r in rows:
            entry = MemoryEntry(
                entry_id=r[0],
                layer=r[1],
                key=r[2],
                content=json.loads(r[3]),
                provenance=r[4],
                trusted=bool(r[5]),
                importance=float(r[6]),
                created_at=float(r[7]),
                entry_hash=r[8],
            )
            self._layers[entry.layer].append(entry)
            if entry.layer == "execution_audit":
                self._audit_chain_tip = entry.entry_hash

    def _persist_entry(self, entry: MemoryEntry) -> None:
        if self.db_path is None:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_entries
                (entry_id, layer, key, content_json, provenance, trusted, importance, created_at, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.entry_id,
                    entry.layer,
                    entry.key,
                    json.dumps(entry.content, default=str),
                    entry.provenance,
                    1 if entry.trusted else 0,
                    entry.importance,
                    entry.created_at,
                    entry.entry_hash,
                ),
            )
            conn.commit()

    def record(
        self,
        layer: str,
        key: str,
        content: Any,
        *,
        provenance: str,
        trusted: bool = True,
        importance: float = 1.0,
    ) -> MemoryEntry:
        if layer == "execution_audit":
            # Hash-chain audit entries so tampering is deterministically detectable
            prev = self._audit_chain_tip
            wrapped = {"prev_hash": prev, "event": content}
            idx = len(self._layers[layer]) + 1
            entry = MemoryEntry(
                entry_id=f"audit-{idx:06d}",
                layer=layer,
                key=key,
                content=wrapped,
                provenance=provenance,
                trusted=True,
                importance=10.0,
            )
            self._audit_chain_tip = entry.entry_hash
        else:
            idx = sum(len(v) for v in self._layers.values()) + 1
            entry = MemoryEntry(
                entry_id=f"{layer[:6]}-{idx:06d}-{int(time.time() * 1000) % 100000}",
                layer=layer,
                key=key,
                content=content,
                provenance=provenance,
                trusted=trusted,
                importance=importance,
            )

        self._layers[layer].append(entry)
        self._persist_entry(entry)

        if layer == "immediate_conversation" and len(self._layers[layer]) > self.max_conversation_turns:
            self.compact_layer("immediate_conversation", keep_recent=self.max_conversation_turns // 2)

        return entry

    def inspect_layer(self, layer: str, trusted_only: bool = False) -> List[Dict[str, Any]]:
        if layer not in MEMORY_LAYERS:
            raise ValueError(f"Unknown memory layer: {layer}")
        items = self._layers[layer]
        if trusted_only:
            items = [e for e in items if e.trusted]
        return [e.to_dict() for e in items]

    def query_semantic(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q_terms = set(query.lower().split())
        scored = []
        for entry in self._layers["semantic_knowledge"]:
            text = json.dumps(entry.content, default=str).lower()
            overlap = sum(1 for t in q_terms if t in text)
            if overlap > 0:
                scored.append((overlap * entry.importance, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [e.to_dict() for _, e in scored[:top_k]]

    def prune_layer(self, layer: str, min_importance: float = 0.5) -> int:
        if layer == "execution_audit":
            raise PermissionError("Execution Audit Memory is immutable and cannot be pruned.")
        before = len(self._layers[layer])
        self._layers[layer] = [e for e in self._layers[layer] if e.importance >= min_importance]
        return before - len(self._layers[layer])

    def compact_layer(self, layer: str, keep_recent: int = 8) -> Dict[str, Any]:
        if layer == "execution_audit":
            raise PermissionError("Execution Audit Memory is immutable and cannot be compacted.")
        entries = self._layers[layer]
        if len(entries) <= keep_recent:
            return {"compacted": False, "remaining": len(entries)}
        evicted = entries[:-keep_recent]
        kept = entries[-keep_recent:]
        summary_text = f"Compacted {len(evicted)} historical entries (keys: {', '.join(e.key for e in evicted[:8])})"
        summary_entry = MemoryEntry(
            entry_id=f"compact-{int(time.time() * 1000)}",
            layer=layer,
            key="compacted_summary",
            content={"summary": summary_text, "evicted_count": len(evicted)},
            provenance="memory_compactor",
            trusted=all(e.trusted for e in evicted),
            importance=1.5,
        )
        self._layers[layer] = [summary_entry] + kept
        return {"compacted": True, "evicted_count": len(evicted), "remaining": len(self._layers[layer])}

    def verify_audit_chain(self) -> bool:
        expected_prev = "0" * 64
        for entry in self._layers["execution_audit"]:
            if not isinstance(entry.content, dict) or entry.content.get("prev_hash") != expected_prev:
                return False
            recomputed = hashlib.sha256(
                json.dumps(
                    {"id": entry.entry_id, "layer": entry.layer, "key": entry.key, "content": entry.content, "prov": entry.provenance},
                    sort_keys=True,
                    default=str,
                ).encode("utf-8")
            ).hexdigest()
            if recomputed != entry.entry_hash:
                return False
            expected_prev = entry.entry_hash
        return True

    def summary(self) -> Dict[str, Any]:
        return {
            "counts": {layer: len(items) for layer, items in self._layers.items()},
            "audit_chain_valid": self.verify_audit_chain(),
        }
