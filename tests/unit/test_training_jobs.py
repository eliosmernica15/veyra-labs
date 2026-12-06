from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from services.api.training_jobs import JobConflict, TrainingJobManager


class _FakeProcess:
    def __init__(self) -> None:
        self._terminated = threading.Event()
        self.returncode: int | None = None

    def wait(self, timeout: float | None = None) -> int:
        if not self._terminated.wait(timeout):
            if timeout is None:
                raise AssertionError("Training process was not released")
            raise subprocess.TimeoutExpired("python", timeout)
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15
        self._terminated.set()

    def kill(self) -> None:
        self.returncode = -9
        self._terminated.set()


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    dataset = root / "datasets" / "processed" / "train.pt"
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b"test-placeholder")
    return root


def _wait_for_status(manager: TrainingJobManager, job_id: str, expected: str) -> dict:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        job = manager.get(job_id)
        if job is not None and job["status"] == expected:
            return job
        time.sleep(0.01)
    raise AssertionError(f"Job {job_id} did not reach {expected}")


def test_training_job_uses_fixed_argv_persists_and_completes(
    tmp_path,
    monkeypatch,
) -> None:
    root = _repo(tmp_path)
    process = _FakeProcess()
    captured: dict = {}

    def fake_popen(args, **kwargs):
        captured.update(args=args, kwargs=kwargs)
        return process

    monkeypatch.setattr("services.api.training_jobs.subprocess.Popen", fake_popen)
    monkeypatch.setenv("VEYRA_API_KEY", "do-not-inherit")
    monkeypatch.setenv("THIRD_PARTY_TOKEN", "also-do-not-inherit")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access-key")
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy-user:proxy-pass@example.invalid")
    manager = TrainingJobManager(root, Path("state.sqlite3"))

    job = manager.create(steps=2, batch_size=1)

    assert job["status"] in {"running", "completed"}
    assert captured["args"][:3] == [
        os.fspath(Path(sys.executable)),
        "-m",
        "ml.training.train_loop",
    ]
    assert captured["kwargs"]["shell"] is False
    assert captured["kwargs"]["cwd"] == root.resolve()
    assert "--data" in captured["args"]
    assert str(root.resolve() / "datasets" / "processed" / "train.pt") in captured["args"]
    assert "VEYRA_API_KEY" not in captured["kwargs"]["env"]
    assert "THIRD_PARTY_TOKEN" not in captured["kwargs"]["env"]
    assert "AWS_ACCESS_KEY_ID" not in captured["kwargs"]["env"]
    assert "HTTPS_PROXY" not in captured["kwargs"]["env"]

    process._terminated.set()
    finished = _wait_for_status(manager, job["id"], "completed")
    assert finished["exit_code"] == 0
    assert manager.get(job["id"]) == finished


def test_training_job_cancel_only_terminates_its_supervised_process(
    tmp_path,
    monkeypatch,
) -> None:
    root = _repo(tmp_path)
    process = _FakeProcess()
    monkeypatch.setattr(
        "services.api.training_jobs.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    manager = TrainingJobManager(root, Path("state.sqlite3"))

    job = manager.create(steps=1, batch_size=1)
    cancelled = manager.cancel(job["id"])

    assert cancelled is not None
    assert cancelled["status"] == "cancelled"
    assert cancelled["exit_code"] == -15


def test_training_job_rejects_conflict_and_invalid_limits(tmp_path, monkeypatch) -> None:
    root = _repo(tmp_path)
    process = _FakeProcess()
    monkeypatch.setattr(
        "services.api.training_jobs.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    manager = TrainingJobManager(root, Path("state.sqlite3"))

    manager.create(steps=1, batch_size=1)
    with pytest.raises(JobConflict):
        manager.create(steps=1, batch_size=1)
    with pytest.raises(ValueError):
        manager.create(steps=101, batch_size=1)
    process.terminate()


def test_recovery_marks_nonterminal_jobs_interrupted_without_signalling(
    tmp_path,
) -> None:
    root = _repo(tmp_path)
    manager = TrainingJobManager(root, Path("state.sqlite3"))
    job_id = "previous-process-job"
    with manager._session() as connection:
        connection.execute(
            """
            INSERT INTO training_jobs
                (id, tenant_id, status, steps, batch_size, created_at, started_at)
            VALUES (?, 'local', 'running', 1, 1, 'created', 'started')
            """,
            (job_id,),
        )
    manager.reconcile_stale_jobs()

    job = manager.get(job_id)
    assert job is not None
    assert job["status"] == "interrupted"


def test_training_jobs_are_scoped_by_tenant(tmp_path):
    root = _repo(tmp_path)
    manager = TrainingJobManager(root, Path("state.sqlite3"))
    with manager._session() as connection:
        connection.executemany(
            """
            INSERT INTO training_jobs
                (id, tenant_id, status, steps, batch_size, created_at)
            VALUES (?, ?, 'completed', 1, 1, 'created')
            """,
            [("job-alpha", "tenant-alpha"), ("job-beta", "tenant-beta")],
        )

    assert manager.get("job-alpha", tenant_id="tenant-alpha")["id"] == "job-alpha"
    assert manager.get("job-alpha", tenant_id="tenant-beta") is None
    assert [job["id"] for job in manager.list("tenant-beta")] == ["job-beta"]
    assert manager.logs("job-alpha", tenant_id="tenant-beta")[0] is None


def test_legacy_training_jobs_are_preserved_but_unassigned(tmp_path):
    root = _repo(tmp_path)
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE training_jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, steps INTEGER NOT NULL,
                batch_size INTEGER NOT NULL, created_at TEXT NOT NULL,
                started_at TEXT, finished_at TEXT, exit_code INTEGER, error TEXT
            )
            """
        )
        connection.execute(
            "INSERT INTO training_jobs (id, status, steps, batch_size, created_at) "
            "VALUES ('legacy-job', 'completed', 1, 1, 'created')"
        )

    manager = TrainingJobManager(root, database)

    assert manager.get("legacy-job") is None
    assert manager.get("legacy-job", tenant_id="legacy-unassigned")["id"] == "legacy-job"


def test_missing_fixed_dataset_fails_before_process_launch(tmp_path, monkeypatch) -> None:
    root = tmp_path / "empty-repo"
    root.mkdir()
    monkeypatch.setattr(
        "services.api.training_jobs.subprocess.Popen",
        lambda *args, **kwargs: pytest.fail("must not start without the fixed dataset"),
    )
    manager = TrainingJobManager(root, Path("state.sqlite3"))

    with pytest.raises(FileNotFoundError):
        manager.create(steps=1, batch_size=1)
