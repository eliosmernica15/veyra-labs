import json
import sqlite3

from services.api import evaluation_runs


def test_evaluation_history_persists_and_retains_latest_results(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation_runs, "MAX_EVALUATION_RUNS", 2)
    db_path = tmp_path / "state.sqlite3"
    store = evaluation_runs.EvaluationRunStore(tmp_path, db_path)

    first = store.save({"checkpoint": "one.pt", "avg_loss": 1.0})
    store.save({"checkpoint": "two.pt", "avg_loss": 2.0})
    third = store.save({"checkpoint": "three.pt", "avg_loss": 3.0})

    reopened = evaluation_runs.EvaluationRunStore(tmp_path, db_path)
    results = reopened.list()["results"]

    assert [item["checkpoint"] for item in results] == ["three.pt", "two.pt"]
    assert results[0]["id"] == third["id"]
    assert results[1]["id"] != first["id"]
    assert results[0]["created_at"]


def test_evaluation_history_is_scoped_by_tenant(tmp_path):
    store = evaluation_runs.EvaluationRunStore(tmp_path, tmp_path / "evaluations.sqlite3")

    alpha = store.save({"checkpoint": "alpha"}, tenant_id="tenant-alpha")
    beta = store.save({"checkpoint": "beta"}, tenant_id="tenant-beta")

    assert store.list("tenant-alpha")["results"] == [alpha]
    assert store.list("tenant-beta")["results"] == [beta]
    assert store.list("local")["results"] == []


def test_legacy_evaluation_rows_are_preserved_but_unassigned(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE evaluation_runs "
            "(id TEXT PRIMARY KEY, created_at TEXT NOT NULL, result_json TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO evaluation_runs VALUES (?, ?, ?)",
            ("legacy", "created", json.dumps({"id": "legacy"})),
        )

    store = evaluation_runs.EvaluationRunStore(tmp_path, database)

    assert store.list("local")["results"] == []
    assert store.list("legacy-unassigned")["results"] == [{"id": "legacy"}]
