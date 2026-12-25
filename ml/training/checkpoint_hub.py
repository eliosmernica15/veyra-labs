#!/usr/bin/env python3
"""Checkpoint manifests, completion markers, verification, and Hugging Face bucket sync.

A checkpoint directory is only eligible for upload once ``write_completed_marker``
has written a ``COMPLETED`` marker. The marker embeds the manifest and the
manifest's SHA-256, so ``verify_checkpoint`` can detect missing, resized,
tampered, or unexpected files without trusting the directory listing.

``HF_TOKEN`` is read from the environment by the ``hf`` CLI itself. It is never
added to a command line, persisted, or printed; commands and captured output are
redacted before they are returned to callers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Mapping, Protocol, Sequence

SCHEMA_VERSION = 1
COMPLETED_MARKER = "COMPLETED"
_MARKER_TEMP_PREFIX = f".{COMPLETED_MARKER}."
_CHUNK_SIZE = 1024 * 1024

_SHA256_HEX = re.compile(r"[a-f0-9]{64}")
_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")
_TOKEN_FLAG = re.compile(r"(?i)(--token(?:=|\s+))\S+")
_TOKEN_ASSIGNMENT = re.compile(r"(?i)\b(HF_TOKEN\s*=\s*)\S+")


class CheckpointHubError(RuntimeError):
    """Base error for checkpoint hub operations."""


class CheckpointNotReadyError(CheckpointHubError):
    """Raised when a checkpoint is missing a valid completion marker."""


class CheckpointSyncError(CheckpointHubError):
    """Raised when the storage CLI reports a failed sync."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def redact_text(text: str) -> str:
    """Remove token-like values from text before it is logged or returned."""
    if not text:
        return text
    redacted = _TOKEN_FLAG.sub(r"\1***", str(text))
    redacted = _TOKEN_ASSIGNMENT.sub(r"\1***", redacted)
    redacted = _HF_TOKEN.sub("***", redacted)
    environment_token = os.environ.get("HF_TOKEN", "")
    if len(environment_token) >= 8:
        redacted = redacted.replace(environment_token, "***")
    return redacted


def redact_command(command: Sequence[str]) -> list[str]:
    """Return a copy of ``command`` with token-like values redacted."""
    return [redact_text(str(part)) for part in command]


# ---------------------------------------------------------------------------
# Command runners
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandRunner(Protocol):
    def run(self, command: Sequence[str]) -> CommandResult: ...


class SubprocessRunner:
    """Run commands for real, without a shell and without touching ``HF_TOKEN``."""

    def run(self, command: Sequence[str]) -> CommandResult:
        completed = subprocess.run(
            [str(part) for part in command],
            capture_output=True,
            text=True,
            check=False,
        )
        return CommandResult(
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )


@dataclass
class RecordingRunner:
    """Test double that records every command instead of executing it."""

    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    calls: list[list[str]] = field(default_factory=list)

    def run(self, command: Sequence[str]) -> CommandResult:
        self.calls.append([str(part) for part in command])
        return CommandResult(self.returncode, self.stdout, self.stderr)

    @property
    def commands(self) -> list[list[str]]:
        return self.calls


# ---------------------------------------------------------------------------
# Manifest and marker
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hub_metadata(path: Path) -> bool:
    return path.name == COMPLETED_MARKER or path.name.startswith(_MARKER_TEMP_PREFIX)


def compute_manifest(checkpoint_dir: str | Path) -> dict:
    """Return a deterministic manifest of every checkpoint file.

    Paths are relative POSIX paths sorted lexicographically. Each entry carries
    the file size and SHA-256. The ``COMPLETED`` marker and its temporary files
    are not part of the manifest.
    """
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {root}")
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or _is_hub_metadata(path):
            continue
        relative = path.relative_to(root)
        entries.append(
            {
                "path": relative.as_posix(),
                "sha256": _sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    entries.sort(key=lambda entry: entry["path"])
    return {"schema_version": SCHEMA_VERSION, "files": entries}


def manifest_sha256(manifest: Mapping) -> str:
    """Hash a manifest canonically so equal manifests always hash equally."""
    payload = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_relative_path(value: object) -> str | None:
    if not isinstance(value, str) or not value or value == "." or "\\" in value:
        return None
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or value != path.as_posix():
        return None
    return value


def _manifest_problems(manifest: object) -> tuple[list[dict], list[str]]:
    """Validate manifest structure and return (entries, problems)."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION:
        return [], ["manifest has an unsupported schema"]
    raw_files = manifest.get("files")
    if not isinstance(raw_files, list):
        return [], ["manifest is missing a files list"]

    entries: list[dict] = []
    problems: list[str] = []
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, dict):
            problems.append("manifest contains a non-object entry")
            continue
        relative = _safe_relative_path(item.get("path"))
        fingerprint = item.get("sha256")
        size = item.get("size")
        if relative is None:
            problems.append("manifest contains an unsafe or invalid path")
            continue
        if relative in seen:
            problems.append(f"manifest contains a duplicate path: {relative}")
            continue
        if not isinstance(fingerprint, str) or not _SHA256_HEX.fullmatch(fingerprint):
            problems.append(f"manifest has an invalid sha256 for {relative}")
            continue
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            problems.append(f"manifest has an invalid size for {relative}")
            continue
        seen.add(relative)
        entries.append({"path": relative, "sha256": fingerprint, "size": size})
    entries.sort(key=lambda entry: entry["path"])
    return entries, problems


def _verify_entries(root: Path, entries: Sequence[dict]) -> list[str]:
    problems: list[str] = []
    for entry in entries:
        relative = entry["path"]
        path = root / relative
        if not path.is_file():
            problems.append(f"missing file: {relative}")
            continue
        size = path.stat().st_size
        if size != entry["size"]:
            problems.append(
                f"size mismatch: {relative} (expected {entry['size']}, found {size})"
            )
            continue
        if _sha256_file(path) != entry["sha256"]:
            problems.append(f"sha256 mismatch: {relative}")
    return problems


def _read_marker(checkpoint_dir: Path) -> dict:
    marker_path = checkpoint_dir / COMPLETED_MARKER
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CheckpointNotReadyError(f"missing {COMPLETED_MARKER} marker") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointNotReadyError(f"invalid {COMPLETED_MARKER} marker: {exc}") from exc
    if not isinstance(marker, dict):
        raise CheckpointNotReadyError(f"invalid {COMPLETED_MARKER} marker: expected an object")
    return marker


def write_completed_marker(checkpoint_dir: str | Path, manifest: Mapping) -> Path:
    """Write ``COMPLETED`` only after every manifest entry verifies on disk."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {root}")
    entries, problems = _manifest_problems(manifest)
    if not entries and not problems:
        problems.append("manifest contains no files")
    problems.extend(_verify_entries(root, entries))
    declared = {entry["path"] for entry in entries}
    actual = {entry["path"] for entry in compute_manifest(root)["files"]}
    problems.extend(f"unexpected file: {unexpected}" for unexpected in sorted(actual - declared))
    if problems:
        raise CheckpointHubError(
            "Refusing to write completion marker: " + "; ".join(problems)
        )

    marker = {
        "schema_version": SCHEMA_VERSION,
        "manifest_sha256": manifest_sha256({"schema_version": SCHEMA_VERSION, "files": entries}),
        "file_count": len(entries),
        "total_bytes": sum(entry["size"] for entry in entries),
        "files": entries,
    }
    target = root / COMPLETED_MARKER
    handle_fd, temporary = tempfile.mkstemp(prefix=_MARKER_TEMP_PREFIX, dir=root)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(marker, indent=2, sort_keys=True, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


def verify_checkpoint(checkpoint_dir: str | Path) -> tuple[bool, list[str]]:
    """Re-hash a checkpoint against its marker and report every problem found."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return False, [f"checkpoint directory does not exist: {root}"]
    marker_path = root / COMPLETED_MARKER
    if not marker_path.is_file():
        return False, [f"missing {COMPLETED_MARKER} marker"]
    try:
        marker = _read_marker(root)
    except CheckpointNotReadyError as exc:
        return False, [str(exc)]

    if marker.get("schema_version") != SCHEMA_VERSION:
        return False, ["marker has an unsupported schema"]
    entries, problems = _manifest_problems(
        {"schema_version": SCHEMA_VERSION, "files": marker.get("files")}
    )
    if problems:
        return False, problems
    if marker.get("manifest_sha256") != manifest_sha256(
        {"schema_version": SCHEMA_VERSION, "files": entries}
    ):
        problems.append("marker manifest hash does not match the embedded manifest")

    problems.extend(_verify_entries(root, entries))

    declared = {entry["path"] for entry in entries}
    actual = {entry["path"] for entry in compute_manifest(root)["files"]}
    for unexpected in sorted(actual - declared):
        problems.append(f"unexpected file: {unexpected}")

    return not problems, problems


# ---------------------------------------------------------------------------
# Hugging Face bucket sync
# ---------------------------------------------------------------------------


def _validate_dest_uri(dest_uri: str) -> str:
    if not isinstance(dest_uri, str) or not re.fullmatch(r"hf://\S+", dest_uri):
        raise ValueError(
            "Destination must be a Hugging Face URI such as "
            f"hf://buckets/<ns>/<bucket>: {dest_uri!r}"
        )
    return dest_uri


def build_sync_command(
    checkpoint_dir: str | Path,
    dest_uri: str,
    *,
    dry_run: bool = True,
    allow_delete: bool = False,
) -> list[str]:
    """Build the ``hf buckets sync`` command, honoring the destructive-sync guard."""
    destination = _validate_dest_uri(dest_uri)
    command = [
        "hf",
        "buckets",
        "sync",
        str(Path(checkpoint_dir)),
        destination,
    ]
    if allow_delete and not dry_run:
        command.append("--delete")
    return command


def sync_checkpoint(
    checkpoint_dir: str | Path,
    dest_uri: str,
    *,
    runner: CommandRunner,
    dry_run: bool = True,
    allow_delete: bool = False,
) -> dict:
    """Sync a verified checkpoint to a bucket, refusing anything without a marker.

    Dry runs never invoke ``runner``. ``--delete`` is only ever added when the
    caller passes both ``allow_delete=True`` and ``dry_run=False``.
    """
    root = Path(checkpoint_dir)
    ready, problems = verify_checkpoint(root)
    if not ready:
        raise CheckpointNotReadyError(
            "Refusing to upload checkpoint without a valid completion marker: "
            + "; ".join(problems)
        )

    marker = _read_marker(root)
    command = build_sync_command(
        root,
        dest_uri,
        dry_run=dry_run,
        allow_delete=allow_delete,
    )
    result = {
        "dest_uri": dest_uri,
        "command": redact_command(command),
        "dry_run": dry_run,
        "executed": False,
        "manifest_sha256": marker.get("manifest_sha256"),
        "file_count": marker.get("file_count"),
        "total_bytes": marker.get("total_bytes"),
        "returncode": None,
        "stdout": "",
        "stderr": "",
    }
    if dry_run:
        return result

    completed = runner.run(command)
    stdout = redact_text(completed.stdout)
    stderr = redact_text(completed.stderr)
    result.update(
        executed=True,
        returncode=completed.returncode,
        stdout=stdout,
        stderr=stderr,
    )
    if completed.returncode != 0:
        detail = stderr.strip() or stdout.strip() or "no output"
        raise CheckpointSyncError(
            f"hf buckets sync failed with exit code {completed.returncode}: {detail}",
            returncode=completed.returncode,
            stdout=stdout,
            stderr=stderr,
        )
    return result
