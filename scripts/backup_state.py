#!/usr/bin/env python3
"""Create and restore verified local SQLite state snapshots."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any


_MANIFEST = "backup-manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _integrity_check(path: Path) -> None:
    with closing(sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)) as db:
        result = db.execute("PRAGMA integrity_check").fetchone()[0]
    if result != "ok":
        raise ValueError(f"SQLite integrity check failed for {path}: {result}")


def _snapshot_database(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with closing(
        sqlite3.connect(f"file:{source.resolve().as_posix()}?mode=ro", uri=True)
    ) as source_db:
        with closing(sqlite3.connect(destination)) as destination_db:
            source_db.backup(destination_db)
    _integrity_check(destination)


def backup_state(source_root: Path, destination: Path) -> dict[str, Any]:
    source_root = source_root.resolve()
    files = sorted(
        {
            *source_root.glob("runs/*.sqlite3"),
            *source_root.glob("runs/tenants/*.sqlite3"),
        }
    )
    if not files:
        raise FileNotFoundError(f"No supported SQLite state files found under {source_root}")
    if destination.exists():
        raise FileExistsError(f"Backup destination already exists: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp) / "snapshot"
        staging.mkdir()
        entries = []
        for source in files:
            if not source.resolve().is_relative_to(source_root):
                raise ValueError(f"State database escapes the source root: {source}")
            relative = source.relative_to(source_root)
            _integrity_check(source)
            target = staging / relative
            _snapshot_database(source, target)
            entries.append({"path": relative.as_posix(), "sha256": _sha256(target)})
        manifest = {"schema_version": 1, "databases": entries}
        (staging / _MANIFEST).write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.rename(staging, destination)
    return manifest


def _validated_entries(backup_root: Path) -> list[tuple[Path, Path, str]]:
    try:
        manifest = json.loads((backup_root / _MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("Backup manifest is missing") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("Backup manifest is invalid JSON") from exc
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("databases"), list)
        or not manifest["databases"]
    ):
        raise ValueError("Unsupported or empty backup manifest")

    entries = []
    seen = set()
    for item in manifest["databases"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid database entry in backup manifest")
        relative = Path(item.get("path", ""))
        fingerprint = item.get("sha256")
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix != ".sqlite3"
            or relative.parts[:1] != ("runs",)
            or len(relative.parts) not in {2, 3}
            or (len(relative.parts) == 3 and relative.parts[1] != "tenants")
            or relative.as_posix() in seen
            or not isinstance(fingerprint, str)
            or not re.fullmatch(r"[a-f0-9]{64}", fingerprint)
        ):
            raise ValueError("Unsafe or invalid database entry in backup manifest")
        seen.add(relative.as_posix())
        source = (backup_root / relative).resolve()
        if not source.is_relative_to(backup_root.resolve()) or not source.is_file():
            raise ValueError("Backup database path is missing or escapes the backup directory")
        if _sha256(source) != fingerprint:
            raise ValueError(f"Backup database fingerprint mismatch: {relative}")
        _integrity_check(source)
        entries.append((source, relative, fingerprint))
    return entries


def restore_state(backup_root: Path, destination_root: Path) -> list[str]:
    backup_root = backup_root.resolve()
    entries = _validated_entries(backup_root)
    if destination_root.exists():
        raise FileExistsError(f"Restore destination must not exist: {destination_root}")
    destination_root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=f".{destination_root.name}-",
        dir=destination_root.parent,
    ) as temp:
        staging = Path(temp) / "restore"
        staging.mkdir()
        for source, relative, _ in entries:
            _snapshot_database(source, staging / relative)
        os.rename(staging, destination_root)
    return [relative.as_posix() for _, relative, _ in entries]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    backup = subparsers.add_parser("backup")
    backup.add_argument("--source-root", type=Path, default=Path.cwd())
    backup.add_argument("--output", type=Path, required=True)
    restore = subparsers.add_parser("restore")
    restore.add_argument("--backup", type=Path, required=True)
    restore.add_argument("--destination-root", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "backup":
        result = backup_state(args.source_root, args.output)
    else:
        result = {"restored": restore_state(args.backup, args.destination_root)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
