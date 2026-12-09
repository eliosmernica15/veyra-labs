import json
import sqlite3

import pytest

from scripts.backup_state import backup_state, restore_state


def _create_database(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as database:
        database.execute("CREATE TABLE state (value TEXT NOT NULL)")
        database.execute("INSERT INTO state VALUES (?)", (value,))


def test_backup_and_restore_preserve_database_snapshot_without_overwrite(tmp_path):
    source_root = tmp_path / "source"
    state_db = source_root / "runs" / "state.sqlite3"
    tenant_db = source_root / "runs" / "tenants" / "tenant.sqlite3"
    _create_database(state_db, "before")
    _create_database(tenant_db, "tenant-before")
    backup = tmp_path / "backup"

    manifest = backup_state(source_root, backup)
    with sqlite3.connect(state_db) as database:
        database.execute("INSERT INTO state VALUES ('after')")
    restored = tmp_path / "restored"

    paths = restore_state(backup, restored)

    assert len(manifest["databases"]) == 2
    assert "runs/state.sqlite3" in paths
    with sqlite3.connect(restored / "runs" / "state.sqlite3") as database:
        assert database.execute("SELECT value FROM state").fetchall() == [("before",)]
    with sqlite3.connect(restored / "runs" / "tenants" / "tenant.sqlite3") as database:
        assert database.execute("SELECT value FROM state").fetchall() == [("tenant-before",)]
    with pytest.raises(FileExistsError, match="must not exist"):
        restore_state(backup, restored)


def test_restore_rejects_unsafe_manifest_paths(tmp_path):
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "backup-manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "databases": [{"path": "../outside.sqlite3", "sha256": "0" * 64}],
        }),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsafe or invalid database entry"):
        restore_state(backup, tmp_path / "restore")
