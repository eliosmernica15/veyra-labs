"""Persistent local evaluation result history."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid
from typing import Any


MAX_EVALUATION_RUNS = 100


class EvaluationRunStore:
    def __init__(self, repo_root: Path, db_path: Path):
        self.repo_root = repo_root.resolve()
        self.db_path = db_path if db_path.is_absolute() else self.repo_root / db_path

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'legacy-unassigned',
                created_at TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
            """
        )
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(evaluation_runs)")}
        if "tenant_id" not in columns:
            connection.execute(
                "ALTER TABLE evaluation_runs ADD COLUMN tenant_id TEXT NOT NULL "
                "DEFAULT 'legacy-unassigned'"
            )
        return connection

    def save(self, result: dict[str, Any], *, tenant_id: str = "local") -> dict[str, Any]:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")
        run = {
            **result,
            "id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        serialized = json.dumps(run, allow_nan=False)
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    "INSERT INTO evaluation_runs (id, tenant_id, created_at, result_json) "
                    "VALUES (?, ?, ?, ?)",
                    (run["id"], tenant_id, run["created_at"], serialized),
                )
                connection.execute(
                    """
                    DELETE FROM evaluation_runs
                    WHERE tenant_id = ? AND id NOT IN (
                        SELECT id FROM evaluation_runs
                        WHERE tenant_id = ?
                        ORDER BY created_at DESC, id DESC
                        LIMIT ?
                    )
                    """,
                    (tenant_id, tenant_id, MAX_EVALUATION_RUNS),
                )
        finally:
            connection.close()
        return run

    def list(self, tenant_id: str = "local") -> dict[str, list[dict[str, Any]]]:
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT result_json FROM evaluation_runs
                WHERE tenant_id = ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (tenant_id, MAX_EVALUATION_RUNS),
            ).fetchall()
            return {"results": [json.loads(row["result_json"]) for row in rows]}
        finally:
            connection.close()
