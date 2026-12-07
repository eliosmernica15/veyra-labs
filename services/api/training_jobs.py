"""Persistent, bounded local training-job lifecycle management."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import uuid
from typing import Any


MAX_STEPS = 100
MAX_BATCH_SIZE = 8
MAX_ACTIVE_JOBS = 1
MAX_LOG_BYTES = 64 * 1024
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "interrupted"}
_SECRET_ENV_MARKERS = (
    "API_KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "AUTH",
    "KEY",
    "PROXY",
)


class JobConflict(Exception):
    """A job cannot be started or changed in the requested state."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class TrainingJobManager:
    def __init__(self, repo_root: Path, db_path: Path):
        self.repo_root = repo_root.resolve()
        self.db_path = db_path if db_path.is_absolute() else self.repo_root / db_path
        self._processes: dict[str, subprocess.Popen] = {}
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS training_jobs (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'legacy-unassigned',
                status TEXT NOT NULL,
                steps INTEGER NOT NULL,
                batch_size INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                exit_code INTEGER,
                error TEXT
            )
            """
        )
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(training_jobs)")}
        if "tenant_id" not in columns:
            connection.execute(
                "ALTER TABLE training_jobs ADD COLUMN tenant_id TEXT NOT NULL "
                "DEFAULT 'legacy-unassigned'"
            )
        return connection

    @contextmanager
    def _session(self):
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def reconcile_stale_jobs(self) -> None:
        """Mark jobs from an earlier API process interrupted; never signal a stored PID."""
        with self._session() as connection:
            connection.execute(
                """
                UPDATE training_jobs
                SET status = 'interrupted', finished_at = ?,
                    error = 'API process restarted; job is no longer supervised'
                WHERE status IN ('starting', 'running', 'cancelling')
                """,
                (_utc_now(),),
            )

    def create(self, steps: int, batch_size: int, *, tenant_id: str = "local") -> dict[str, Any]:
        if not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be between 1 and {MAX_STEPS}")
        if not 1 <= batch_size <= MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
        if not tenant_id:
            raise ValueError("tenant_id must not be empty")

        dataset = (self.repo_root / "datasets" / "processed" / "train.pt").resolve()
        if not dataset.is_relative_to(self.repo_root):
            raise ValueError("The fixed training dataset must be inside the repository")
        if not dataset.is_file():
            raise FileNotFoundError("The fixed training dataset datasets/processed/train.pt is unavailable")

        job_id = uuid.uuid4().hex
        now = _utc_now()
        with self._session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            active = connection.execute(
                "SELECT COUNT(*) FROM training_jobs "
                "WHERE status IN ('starting', 'running', 'cancelling')"
            ).fetchone()[0]
            if active >= MAX_ACTIVE_JOBS:
                raise JobConflict("A local training job is already active")
            connection.execute(
                """
                INSERT INTO training_jobs (id, tenant_id, status, steps, batch_size, created_at)
                VALUES (?, ?, 'starting', ?, ?, ?)
                """,
                (job_id, tenant_id, steps, batch_size, now),
            )

        try:
            job_dir = self._job_dir(job_id)
            job_dir.mkdir(parents=True, exist_ok=False)
            output_dir = job_dir / "output"
            output_dir.mkdir()
            log_path = job_dir / "training.log"
            log_file = log_path.open("ab")
            command = [
                sys.executable,
                "-m",
                "ml.training.train_loop",
                "--data",
                str(dataset),
                "--output-dir",
                str(output_dir),
                "--steps",
                str(steps),
                "--batch-size",
                str(batch_size),
            ]
            environment = os.environ.copy()
            for name in tuple(environment):
                if any(marker in name.upper() for marker in _SECRET_ENV_MARKERS):
                    environment.pop(name, None)
            environment["PYTHONUNBUFFERED"] = "1"
            try:
                process = subprocess.Popen(
                    command,
                    cwd=self.repo_root,
                    stdin=subprocess.DEVNULL,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    shell=False,
                    env=environment,
                )
            finally:
                log_file.close()
        except Exception as exc:
            self._finish(job_id, "failed", None, f"Could not launch training process: {type(exc).__name__}")
            raise

        with self._lock:
            self._processes[job_id] = process
        with self._session() as connection:
            connection.execute(
                "UPDATE training_jobs SET status = 'running', started_at = ? WHERE id = ? AND status = 'starting'",
                (_utc_now(), job_id),
            )
        threading.Thread(
            target=self._watch_process,
            args=(job_id, process, tenant_id),
            name=f"training-job-{job_id[:8]}",
            daemon=True,
        ).start()
        return self.get(job_id, tenant_id=tenant_id)

    def _job_dir(self, job_id: str) -> Path:
        runs_root = (self.repo_root / "runs").resolve()
        if not runs_root.is_relative_to(self.repo_root):
            raise ValueError("The runs directory must be inside the repository")
        jobs_root = (self.repo_root / "runs" / "training_jobs").resolve()
        if not jobs_root.is_relative_to(runs_root):
            raise ValueError("Training job directories must remain inside runs")
        return jobs_root / job_id

    def _watch_process(self, job_id: str, process: subprocess.Popen, tenant_id: str) -> None:
        exit_code = process.wait()
        job = self.get(job_id, tenant_id=tenant_id)
        if job is not None and job["status"] == "cancelling":
            self._finish(job_id, "cancelled", exit_code, None)
        else:
            self._finish(
                job_id,
                "completed" if exit_code == 0 else "failed",
                exit_code,
                None if exit_code == 0 else f"Training process exited with code {exit_code}",
            )
        with self._lock:
            self._processes.pop(job_id, None)

    def _finish(self, job_id: str, status: str, exit_code: int | None, error: str | None) -> None:
        with self._session() as connection:
            connection.execute(
                """
                UPDATE training_jobs
                SET status = ?, finished_at = COALESCE(finished_at, ?),
                    exit_code = ?, error = ?
                WHERE id = ? AND status NOT IN ('completed', 'failed', 'cancelled', 'interrupted')
                """,
                (status, _utc_now(), exit_code, error, job_id),
            )

    def cancel(self, job_id: str, *, tenant_id: str = "local") -> dict[str, Any] | None:
        with self._lock:
            process = self._processes.get(job_id)
            job = self.get(job_id, tenant_id=tenant_id)
            if job is None:
                return None
            if job["status"] in TERMINAL_STATUSES:
                return job
            if process is None:
                raise JobConflict("This API process does not supervise the job and cannot cancel it")
            with self._session() as connection:
                cursor = connection.execute(
                    "UPDATE training_jobs SET status = 'cancelling' "
                    "WHERE id = ? AND tenant_id = ? AND status = 'running'",
                    (job_id, tenant_id),
                )
                if cursor.rowcount == 0:
                    return self.get(job_id, tenant_id=tenant_id)
            try:
                process.terminate()
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            self._finish(job_id, "cancelled", process.returncode, None)
            return self.get(job_id, tenant_id=tenant_id)

    def get(self, job_id: str, *, tenant_id: str = "local") -> dict[str, Any] | None:
        with self._session() as connection:
            row = connection.execute(
                "SELECT * FROM training_jobs WHERE id = ? AND tenant_id = ?",
                (job_id, tenant_id),
            ).fetchone()
        return dict(row) if row else None

    def list(self, tenant_id: str = "local") -> list[dict[str, Any]]:
        with self._session() as connection:
            rows = connection.execute(
                "SELECT * FROM training_jobs WHERE tenant_id = ? "
                "ORDER BY created_at DESC LIMIT 100",
                (tenant_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def logs(
        self,
        job_id: str,
        *,
        tenant_id: str = "local",
    ) -> tuple[dict[str, Any] | None, str, bool]:
        job = self.get(job_id, tenant_id=tenant_id)
        if job is None:
            return None, "", False
        path = self._job_dir(job_id) / "training.log"
        try:
            with path.open("rb") as log_file:
                log_file.seek(0, os.SEEK_END)
                size = log_file.tell()
                truncated = size > MAX_LOG_BYTES
                log_file.seek(max(0, size - MAX_LOG_BYTES))
                content = log_file.read(MAX_LOG_BYTES).decode("utf-8", errors="replace")
        except FileNotFoundError:
            content, truncated = "", False
        return job, content, truncated
