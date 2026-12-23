#!/usr/bin/env python3
"""Verify a packaged Soren release directory against its manifest (WP15).

Usage::

    python scripts/verify_soren_artifacts.py releases/soren-125m-v0.1
    python scripts/verify_soren_artifacts.py releases/soren-125m-v0.1 \\
        --expected-manifest-sha256 <recorded sha256> --json

Checks every file listed in ``manifest.json`` (presence, size and SHA-256),
detects extra or tampered files, optionally compares the canonical manifest
hash against a recorded value, and - whenever a ``COMPLETED`` marker exists -
re-verifies the directory with ``ml/training/checkpoint_hub.py`` (pass
``--require-completed`` to make a missing marker a failure).

Exit codes: ``0`` verified, ``1`` verification failed, ``2`` invalid input
(missing directory, unreadable manifest, malformed expected hash).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.training.checkpoint_hub import (  # noqa: E402
    COMPLETED_MARKER,
    SCHEMA_VERSION,
    manifest_sha256,
    verify_checkpoint,
)

MANIFEST_FILENAME = "manifest.json"
VERIFICATION_SCHEMA = "soren.artifact_verification.v1"
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_RESERVED_NAMES = frozenset({MANIFEST_FILENAME, COMPLETED_MARKER})

EXIT_VERIFIED = 0
EXIT_FAILED = 1
EXIT_INVALID = 2


class ManifestError(ValueError):
    """Raised when manifest.json is missing or malformed."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value or value == "." or "\\" in value:
        return None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or value != path.as_posix():
        return None
    return value


def load_manifest(release_dir: Path) -> dict:
    """Read and structurally validate ``manifest.json``."""
    manifest_path = release_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ManifestError(f"missing {MANIFEST_FILENAME} in {release_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{MANIFEST_FILENAME} is not readable JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"{MANIFEST_FILENAME} has an unsupported schema")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ManifestError(f"{MANIFEST_FILENAME} is missing a files list")

    seen: set[str] = set()
    for item in files:
        if not isinstance(item, dict):
            raise ManifestError(f"{MANIFEST_FILENAME} contains a non-object entry")
        relative = _safe_relative_path(item.get("path"))
        if relative is None:
            raise ManifestError(f"{MANIFEST_FILENAME} contains an unsafe or invalid path")
        if relative in seen:
            raise ManifestError(f"{MANIFEST_FILENAME} contains a duplicate path: {relative}")
        seen.add(relative)
        digest = item.get("sha256")
        size = item.get("size")
        if not isinstance(digest, str) or not _SHA256_HEX.fullmatch(digest):
            raise ManifestError(f"{MANIFEST_FILENAME} has an invalid sha256 for {relative}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ManifestError(f"{MANIFEST_FILENAME} has an invalid size for {relative}")
    return manifest


def _actual_files(release_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for path in sorted(release_dir.rglob("*")):
        if path.is_symlink():
            found[path.relative_to(release_dir).as_posix()] = path
        elif path.is_file():
            found[path.relative_to(release_dir).as_posix()] = path
    return found


def verify_release(
    release_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
    require_completed: bool = False,
) -> dict[str, Any]:
    """Verify one release directory and return a deterministic result object.

    Raises :class:`ManifestError` when the input is invalid (exit code 2);
    verification problems are reported in ``problems`` (exit code 1).
    """
    root = Path(release_dir)
    if not root.is_dir():
        raise ManifestError(f"release directory does not exist: {root}")
    if expected_manifest_sha256 is not None and not _SHA256_HEX.fullmatch(expected_manifest_sha256):
        raise ManifestError("expected manifest hash must be a 64-character lowercase hex SHA-256")

    manifest = load_manifest(root)
    entries = manifest["files"]
    declared = {entry["path"]: entry for entry in entries}
    actual = _actual_files(root)

    problems: list[str] = []
    for relative, entry in sorted(declared.items()):
        path = actual.get(relative)
        if path is None:
            problems.append(f"missing file: {relative}")
            continue
        if path.is_symlink():
            problems.append(f"unexpected symlink: {relative}")
            continue
        size = path.stat().st_size
        if size != entry["size"]:
            problems.append(
                f"size mismatch: {relative} (expected {entry['size']}, found {size})"
            )
            continue
        if _sha256_file(path) != entry["sha256"]:
            problems.append(f"sha256 mismatch: {relative}")

    for relative in sorted(set(actual) - set(declared)):
        if relative in _RESERVED_NAMES:
            continue
        problems.append(f"unexpected file: {relative}")

    completed_path = root / COMPLETED_MARKER
    completed_present = completed_path.is_file()
    completed_manifest_sha256: str | None = None
    if completed_present:
        try:
            completed_manifest_sha256 = json.loads(
                completed_path.read_text(encoding="utf-8")
            ).get("manifest_sha256")
        except (OSError, json.JSONDecodeError):
            completed_manifest_sha256 = None
        ready, marker_problems = verify_checkpoint(root)
        if not ready:
            problems.extend(f"completed marker: {item}" for item in marker_problems)
    elif require_completed:
        problems.append(f"missing {COMPLETED_MARKER} marker")

    computed_manifest_sha256 = manifest_sha256(manifest)
    if (
        expected_manifest_sha256 is not None
        and expected_manifest_sha256 != computed_manifest_sha256
    ):
        problems.append(
            "manifest sha256 mismatch: expected "
            f"{expected_manifest_sha256}, computed {computed_manifest_sha256}"
        )

    return {
        "schema": VERIFICATION_SCHEMA,
        "release_dir": str(root),
        "manifest_sha256": computed_manifest_sha256,
        "expected_manifest_sha256": expected_manifest_sha256,
        "completed_marker": completed_present,
        "completed_manifest_sha256": completed_manifest_sha256,
        "files_checked": len(declared),
        "passed": not problems,
        "problems": sorted(problems),
    }


def _invalid_result(release_dir: str, message: str) -> dict[str, Any]:
    return {
        "schema": VERIFICATION_SCHEMA,
        "release_dir": release_dir,
        "manifest_sha256": None,
        "expected_manifest_sha256": None,
        "completed_marker": False,
        "completed_manifest_sha256": None,
        "files_checked": 0,
        "passed": False,
        "invalid_input": True,
        "problems": [message],
    }


def _summary(result: dict[str, Any]) -> str:
    lines = [f"release: {result['release_dir']}"]
    if result.get("invalid_input"):
        lines.append(f"  invalid input: {result['problems'][0]}")
        return "\n".join(lines)
    lines.append(f"  manifest_sha256: {result['manifest_sha256']}")
    if result["expected_manifest_sha256"] is not None:
        lines.append(f"  expected:        {result['expected_manifest_sha256']}")
    if result["completed_marker"]:
        lines.append(f"  completed marker: {result['completed_manifest_sha256']}")
    lines.append(f"  files checked: {result['files_checked']}")
    if result["passed"]:
        lines.append("  result: VERIFIED")
    else:
        lines.append("  result: FAILED")
        for problem in result["problems"]:
            lines.append(f"    - {problem}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify a packaged Soren release directory against its manifest.",
    )
    parser.add_argument("release_dir", type=Path,
                        help="Release directory containing manifest.json")
    parser.add_argument("--expected-manifest-sha256", default=None,
                        help="Recorded manifest hash the release must match")
    parser.add_argument("--require-completed", action="store_true",
                        help="Fail when the COMPLETED marker is missing")
    parser.add_argument("--json", action="store_true",
                        help="Print the deterministic JSON result instead of a summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = verify_release(
            args.release_dir,
            expected_manifest_sha256=args.expected_manifest_sha256,
            require_completed=args.require_completed,
        )
    except ManifestError as exc:
        if args.json:
            print(json.dumps(_invalid_result(str(args.release_dir), str(exc)),
                             indent=2, sort_keys=True))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_INVALID

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(_summary(result))
    return EXIT_VERIFIED if result["passed"] else EXIT_FAILED


if __name__ == "__main__":
    raise SystemExit(main())
