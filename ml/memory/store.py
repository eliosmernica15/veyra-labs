#!/usr/bin/env python3
"""Scoped persistent memory backed by SQLite (ASCEND-5 §5.6/§14).

Scopes are isolated by ``(scope, owner_id)`` — conversation, project,
knowledge, task and user-approved persistent memory never leak into
each other. Every record carries provenance (source, actor, timestamp)
and deletion is a first-class, audited operation. Secrets are rejected
at write time using the existing redaction patterns' philosophy:
memory stores facts the user approved, never credentials.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

MEMORY_SCOPES = ("conversation", "project", "knowledge", "task", "user")
_SECRET_RE = re.compile(
    r"(api[_-]?key|password|secret|token)\s*[:=]\s*\S+|-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.I)


@dataclass
class MemoryRecord:
    id: str
    scope: str
    owner_id: str
    key: str
    content: str
    metadata: Dict[str, Any]
    source: str
    created_at: float
    updated_at: float
    deleted: bool = False


def _expired(record: MemoryRecord) -> bool:
    expiry = record.metadata.get("expires_at")
    # Malformed legacy metadata is not promoted to active memory.
    return expiry is not None and (isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or
                                   not math.isfinite(expiry) or expiry <= time.time())


class MemoryStore:
    def __init__(self, db_path: Path | str = Path(".agent_memory/veyra_memory.db")):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory (
                    id TEXT PRIMARY KEY, scope TEXT NOT NULL, owner_id TEXT NOT NULL,
                    key TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL,
                    source TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_mem_scope_owner ON memory(scope, owner_id, deleted);
                CREATE TABLE IF NOT EXISTS memory_audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,
                    action TEXT NOT NULL, record_id TEXT, scope TEXT, owner_id TEXT, detail TEXT
                );
                """
            )
            self._conn.commit()

    def _audit(self, action: str, record_id: Optional[str], scope: str, owner_id: str, detail: str = "") -> None:
        self._conn.execute(
            "INSERT INTO memory_audit (ts, action, record_id, scope, owner_id, detail) VALUES (?,?,?,?,?,?)",
            (time.time(), action, record_id, scope, owner_id, detail))

    def remember(self, scope: str, owner_id: str, key: str, content: str, *,
                 source: str = "user", metadata: Optional[Dict[str, Any]] = None) -> MemoryRecord:
        if scope not in MEMORY_SCOPES:
            raise ValueError(f"scope must be one of {MEMORY_SCOPES}, got {scope!r}")
        if _SECRET_RE.search(content) or _SECRET_RE.search(key):
            raise ValueError("refusing to store apparent secrets in memory")
        if not owner_id or not key or len(owner_id) > 200 or len(key) > 200:
            raise ValueError("owner_id and key must be nonempty and at most 200 characters")
        metadata = dict(metadata or {})
        expires = metadata.get("expires_at")
        now = time.time()
        if expires is not None and (isinstance(expires, bool) or not isinstance(expires, (int, float)) or
                                    not math.isfinite(expires) or expires <= now):
            raise ValueError("expires_at must be a finite future Unix timestamp")
        record_id = uuid.uuid5(uuid.NAMESPACE_URL, f"veyra:{scope}:{owner_id}:{key}").hex[:32]
        meta_json = json.dumps(metadata, sort_keys=True, default=str)
        with self._lock:
            # Upsert within (scope, owner, key): re-remembering updates provenance history via audit.
            existing = self._conn.execute(
                "SELECT id, deleted FROM memory WHERE scope=? AND owner_id=? AND key=?",
                (scope, owner_id, key)).fetchone()
            if existing:
                record_id = existing["id"]
                self._conn.execute(
                    "UPDATE memory SET content=?, metadata=?, source=?, updated_at=?, deleted=0 WHERE id=?",
                    (content, meta_json, source, now, record_id))
                self._audit("restore" if existing["deleted"] else "update", record_id, scope, owner_id, source)
            else:
                self._conn.execute(
                    "INSERT INTO memory (id,scope,owner_id,key,content,metadata,source,created_at,updated_at,deleted)"
                    " VALUES (?,?,?,?,?,?,?,?,?,0)",
                    (record_id, scope, owner_id, key, content, meta_json, source, now, now))
                self._audit("create", record_id, scope, owner_id, source)
            self._conn.commit()
        return self.get_by_id(record_id)  # type: ignore[return-value]

    def get(self, scope: str, owner_id: str, key: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memory WHERE scope=? AND owner_id=? AND key=? AND deleted=0",
                (scope, owner_id, key)).fetchone()
        record = self._row_to_record(row) if row else None
        return record if record and not _expired(record) else None

    def get_by_id(self, record_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memory WHERE id=? AND deleted=0", (record_id,)).fetchone()
        record = self._row_to_record(row) if row else None
        return record if record and not _expired(record) else None

    def list_records(self, scope: Optional[str] = None, owner_id: Optional[str] = None,
                     include_deleted: bool = False) -> List[MemoryRecord]:
        clauses, params = [], []
        if not include_deleted:
            clauses.append("deleted=0")
        if scope is not None:
            clauses.append("scope=?"); params.append(scope)
        if owner_id is not None:
            clauses.append("owner_id=?"); params.append(owner_id)
        sql = "SELECT * FROM memory" + (" WHERE " + " AND ".join(clauses) if clauses else "") + " ORDER BY updated_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        records = [self._row_to_record(r) for r in rows]
        return records if include_deleted else [r for r in records if not _expired(r)]

    def delete(self, scope: str, owner_id: str, key: str, *, actor: str = "user") -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM memory WHERE scope=? AND owner_id=? AND key=? AND deleted=0",
                (scope, owner_id, key)).fetchone()
            if not row:
                return False
            self._conn.execute("UPDATE memory SET deleted=1, updated_at=? WHERE id=?", (time.time(), row["id"]))
            self._audit("delete", row["id"], scope, owner_id, f"actor={actor}")
            self._conn.commit()
            return True

    def search(self, query: str, *, scope: Optional[str] = None, owner_id: Optional[str] = None,
               limit: int = 10) -> List[Dict[str, Any]]:
        """TF-scored search restricted to the requested scope/owner."""
        from ml.retrieval.engine import tokenize
        records = self.list_records(scope=scope, owner_id=owner_id)
        q_tokens = set(tokenize(query))
        scored = []
        for rec in records:
            text_tokens = tokenize(rec.key + " " + rec.content)
            overlap = len(q_tokens & set(text_tokens))
            occurrences = sum(text_tokens.count(t) for t in q_tokens)
            score = overlap * 2.0 + occurrences
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda kv: -kv[0])
        return [{"record": asdict(rec), "score": score,
                 "provenance": f"memory:{rec.scope}/{rec.owner_id} source={rec.source}"}
                for score, rec in scored[:limit]]

    def audit_trail(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_audit ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for rec in self.list_records():
            counts[rec.scope] = counts.get(rec.scope, 0) + 1
        return {"total_active": sum(counts.values()), "by_scope": counts,
                "db_path": str(self.db_path)}

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"], scope=row["scope"], owner_id=row["owner_id"], key=row["key"],
            content=row["content"], metadata=json.loads(row["metadata"] or "{}"),
            source=row["source"], created_at=row["created_at"], updated_at=row["updated_at"],
            deleted=bool(row["deleted"]))

    def close(self) -> None:
        with self._lock:
            self._conn.close()
