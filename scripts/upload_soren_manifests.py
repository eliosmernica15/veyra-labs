#!/usr/bin/env python3
"""Upload Soren provenance/manifests to the private HF dataset repo.

Dry-run by default: nothing is executed through the runner and no
authentication is required until ``--execute`` is passed. Execute mode
checks ``hf auth whoami`` first, then uploads each allowlisted metadata
file with ``hf upload <repo> <local_path> <path_in_repo> --repo-type
dataset`` (the ``huggingface_hub`` 0.36.2 syntax), via subprocess argv
lists through the injected runner.

Only curated metadata is uploaded, under the ``manifests/`` prefix of
``eliosmernica15/soren-datasets``; weights, dataset corpus files, and
secrets are never uploaded. Every bundle file is refused when it exceeds
10 MB or matches a secret pattern (HF/GitHub/OpenAI/AWS token shapes,
private-key blocks, or ``token``/``key``/``password`` style assignments).
The generated ``manifests/artifact_hashes.json`` records full SHA-256,
size, and path for every git-tracked file under ``checkpoints/`` and
``datasets/`` (the pattern from ``docs/SOREN_BASELINE_AUDIT.md`` section 3,
computed fresh). ``HF_TOKEN`` is read from the environment by the ``hf``
CLI; it is never accepted as an argument, printed, or persisted.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.training.hf_cli import (
    SubprocessRunner,
    redact_command,
    redact_text,
)
from ml.training.checkpoint_hub import CommandRunner

DATASET_REPO = "eliosmernica15/soren-datasets"
REPO_TYPE = "dataset"
MANIFESTS_PREFIX = "manifests"
GENERATED_RELPATH = f"{MANIFESTS_PREFIX}/artifact_hashes.json"
MAX_FILE_BYTES = 10 * 1024 * 1024
ARTIFACT_DIRS = ("checkpoints", "datasets")

EXACT_ALLOWLIST = frozenset(
    {
        "docs/soren/SOREN_SCHEMAS.md",
        "docs/soren/SOREN_RELEASE_LIFECYCLE.md",
        "docs/soren/SOREN_BUDGET_GUARDRAILS.md",
        "docs/SOREN_PROGRESS_REPORT.md",
        "docs/SOREN_BASELINE_AUDIT.md",
    }
)
# Directory -> suffix allowlists (single level only, e.g. configs/remote/*.yaml).
GLOB_ALLOWLIST_DIRS = {
    "configs/remote": ".yaml",
    "configs/soren": ".yaml",
}

_WHOAMI = ["hf", "auth", "whoami"]
_CHUNK_SIZE = 1024 * 1024

_PLACEHOLDER_VALUES = {"", "***", "********", "<redacted>", "redacted", "none", "null"}


class ManifestUploadError(RuntimeError):
    """Raised when a bundle file is refused or an upload command fails."""


# (pattern name, regex). Names only are ever reported in errors, never the
# matched secret value itself.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{16,}")),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b(api[_-]?key|apikey|secret(?:[_-]?key)?|password|passwd|pwd|"
            r"access[_-]?token|auth[_-]?token|hf[_-]?token|openai_api_key|"
            r"aws_secret_access_key|private[_-]?key)\b\s*[:=]\s*\"?([^\s\"',;]{8,})"
        ),
    ),
)


def _posix(path: Path | str) -> str:
    return str(path).replace("\\", "/")


def is_allowlisted(rel_path: str) -> bool:
    """Return True when ``rel_path`` (POSIX, repo-relative) is in the bundle."""
    rel = _posix(rel_path).strip("/")
    if not rel or ".." in rel.split("/") or rel.startswith("."):
        return False
    if rel == GENERATED_RELPATH:
        return True
    if rel in EXACT_ALLOWLIST:
        return True
    parent, _, name = rel.rpartition("/")
    suffix = GLOB_ALLOWLIST_DIRS.get(parent)
    return suffix is not None and name.endswith(suffix) and name != suffix


def find_secret_patterns(text: str) -> list[str]:
    """Return names of secret patterns matched by ``text`` (values never leak)."""
    hits: list[str] = []
    for name, pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text or ""):
            if name == "secret_assignment":
                value = match.group(2).strip("\"'").lower()
                if (
                    value in _PLACEHOLDER_VALUES
                    or value.startswith("*")
                    or value.startswith("<")
                    or "example" in value
                    or "placeholder" in value
                ):
                    continue
            hits.append(name)
            break
    return hits


def sha256_file(path: Path) -> str:
    """Return the full lowercase hex SHA-256 of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_file_content(
    rel_path: str,
    *,
    size: int,
    text: str,
    max_bytes: int = MAX_FILE_BYTES,
) -> None:
    """Refuse oversized or secret-bearing content. Errors name only the pattern."""
    if size > max_bytes:
        raise ManifestUploadError(
            f"Refusing oversized file {rel_path}: {size} bytes exceeds "
            f"{max_bytes} bytes (10 MB) limit"
        )
    hits = find_secret_patterns(text)
    if hits:
        raise ManifestUploadError(
            f"Refusing to upload {rel_path}: matches secret pattern(s): {', '.join(hits)}"
        )


def validate_bundle_file(
    path: Path,
    rel_path: str,
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> None:
    """Refuse a non-allowlisted, oversized, or secret-bearing source file."""
    if not is_allowlisted(rel_path):
        raise ManifestUploadError(
            f"Refusing non-allowlisted path {rel_path}: not in the WP44 metadata bundle"
        )
    size = Path(path).stat().st_size
    if size > max_bytes:
        raise ManifestUploadError(
            f"Refusing oversized file {rel_path}: {size} bytes exceeds "
            f"{max_bytes} bytes (10 MB) limit"
        )
    text = Path(path).read_bytes().decode("utf-8", errors="ignore")
    validate_file_content(rel_path, size=size, text=text, max_bytes=max_bytes)


class BundleEntry:
    """One file destined for ``manifests/`` in the dataset repo."""

    def __init__(
        self,
        *,
        rel_path: str,
        sha256: str,
        size: int,
        source_path: Path | None = None,
        content_bytes: bytes | None = None,
    ) -> None:
        self.rel_path = rel_path
        self.repo_path = rel_path if "/" in rel_path else f"{MANIFESTS_PREFIX}/{rel_path}"
        if not self.repo_path.startswith(f"{MANIFESTS_PREFIX}/"):
            self.repo_path = f"{MANIFESTS_PREFIX}/{self.repo_path}"
        self.sha256 = sha256
        self.size = size
        self.source_path = source_path
        self.content_bytes = content_bytes

    @property
    def generated(self) -> bool:
        return self.content_bytes is not None

    def to_dict(self) -> dict:
        return {
            "path": self.rel_path,
            "repo_path": self.repo_path,
            "sha256": self.sha256,
            "size": self.size,
            "generated": self.generated,
        }


def _git_lines(root: Path, args: Sequence[str]) -> list[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return []
    if completed.returncode != 0:
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def discover_tracked_artifacts(root: Path) -> list[str]:
    """Git-tracked files under ``checkpoints/`` and ``datasets/`` (sorted, POSIX)."""
    root = Path(root)
    lines = _git_lines(root, ["ls-files", *ARTIFACT_DIRS])
    if lines:
        return sorted(_posix(line) for line in lines)
    fallback: list[str] = []
    for dirname in ARTIFACT_DIRS:
        base = root / dirname
        if base.is_dir():
            fallback.extend(
                _posix(path.relative_to(root)) for path in base.rglob("*") if path.is_file()
            )
    return sorted(fallback)


def _git_head(root: Path) -> str:
    lines = _git_lines(Path(root), ["rev-parse", "HEAD"])
    return lines[0] if lines else ""


def build_artifact_hashes(
    root: Path,
    artifact_paths: Sequence[str],
    *,
    source_commit: str = "",
) -> dict:
    """Hash every artifact fresh: full SHA-256 + size + path, sorted, deterministic."""
    root = Path(root)
    files = []
    for rel in sorted({_posix(p) for p in artifact_paths}):
        path = root / rel
        if not path.is_file():
            raise ManifestUploadError(f"Tracked artifact missing on disk: {rel}")
        files.append({"path": rel, "sha256": sha256_file(path), "size": path.stat().st_size})
    return {
        "schema": "soren.artifact_hashes.v1",
        "source_commit": source_commit,
        "file_count": len(files),
        "total_bytes": sum(entry["size"] for entry in files),
        "files": files,
    }


def serialize_artifact_hashes(manifest: dict) -> bytes:
    """Canonical bytes for ``artifact_hashes.json`` (sorted keys, trailing newline)."""
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")


def collect_bundle(
    root: Path,
    *,
    artifact_paths: Sequence[str] | None = None,
    source_commit: str | None = None,
    max_bytes: int = MAX_FILE_BYTES,
) -> list[BundleEntry]:
    """Select and validate the curated bundle under ``root``.

    Only allowlisted docs/configs are selected, plus the generated
    ``manifests/artifact_hashes.json``. Raises :class:`ManifestUploadError`
    for missing, oversized, or secret-bearing files.
    """
    root = Path(root)
    rel_paths: set[str] = set(EXACT_ALLOWLIST)
    for dirname, suffix in GLOB_ALLOWLIST_DIRS.items():
        base = root / dirname
        if base.is_dir():
            rel_paths.update(
                _posix(path.relative_to(root))
                for path in sorted(base.glob(f"*{suffix}"))
                if path.is_file()
            )

    entries: list[BundleEntry] = []
    for rel in sorted(rel_paths):
        if not is_allowlisted(rel):
            continue
        path = root / rel
        if not path.is_file():
            raise ManifestUploadError(f"Allowlisted bundle file missing: {rel}")
        validate_bundle_file(path, rel, max_bytes=max_bytes)
        repo_rel = f"{MANIFESTS_PREFIX}/{rel}"
        entries.append(
            BundleEntry(
                rel_path=repo_rel,
                sha256=sha256_file(path),
                size=path.stat().st_size,
                source_path=path,
            )
        )

    artifacts = (
        list(artifact_paths)
        if artifact_paths is not None
        else discover_tracked_artifacts(root)
    )
    commit = _git_head(root) if source_commit is None else source_commit
    content = serialize_artifact_hashes(
        build_artifact_hashes(root, artifacts, source_commit=commit)
    )
    validate_file_content(
        GENERATED_RELPATH,
        size=len(content),
        text=content.decode("utf-8", errors="ignore"),
        max_bytes=max_bytes,
    )
    entries.append(
        BundleEntry(
            rel_path=GENERATED_RELPATH,
            sha256=sha256_bytes(content),
            size=len(content),
            content_bytes=content,
        )
    )
    entries.sort(key=lambda entry: entry.repo_path)
    return entries


def build_upload_command(
    local_path: Path | str,
    repo_path: str,
    *,
    repo: str = DATASET_REPO,
) -> list[str]:
    """``hf upload`` argv for huggingface_hub 0.36.2 (no ``--token`` ever)."""
    return ["hf", "upload", repo, str(local_path), repo_path, "--repo-type", REPO_TYPE]


def validate_bundle(entries: Sequence[BundleEntry]) -> None:
    """Refuse any entry outside the allowlist/size/secret gates."""
    for entry in entries:
        source_rel = entry.rel_path[len(MANIFESTS_PREFIX) + 1 :]
        if entry.generated:
            if entry.rel_path != GENERATED_RELPATH:
                raise ManifestUploadError(
                    f"Refusing unexpected generated bundle entry: {entry.rel_path}"
                )
            continue
        if not is_allowlisted(source_rel):
            raise ManifestUploadError(
                f"Refusing non-allowlisted path {source_rel}: not in the WP44 metadata bundle"
            )


def upload_bundle(
    entries: Sequence[BundleEntry],
    *,
    execute: bool,
    runner: CommandRunner,
    repo: str = DATASET_REPO,
    out: Callable[[str], None] = print,
) -> dict:
    """Plan (dry-run) or perform the uploads. Dry-run executes nothing."""
    validate_bundle(entries)
    mode = "execute" if execute else "dry-run"
    for entry in entries:
        out(f"[{mode}] {entry.sha256} size={entry.size} {entry.repo_path}")

    if not execute:
        commands = [
            build_upload_command(
                entry.source_path if entry.source_path is not None else Path(entry.rel_path),
                entry.repo_path,
                repo=repo,
            )
            for entry in entries
        ]
        for command in commands:
            out(f"[dry-run] {' '.join(redact_command(command))}")
        out("[dry-run] No commands were executed. Re-run with --execute to upload.")
        return {
            "executed": False,
            "repo": repo,
            "files": [entry.to_dict() for entry in entries],
            "commands": [redact_command(c) for c in commands],
            "results": [],
        }

    whoami = runner.run(_WHOAMI)
    if whoami.returncode != 0:
        detail = redact_text(whoami.stderr or whoami.stdout).strip()
        message = (
            "Not logged in to Hugging Face. Run `hf auth login` "
            "(or export HF_TOKEN) and retry; no files were uploaded."
        )
        if detail:
            message = f"{message} Detail: {detail}"
        raise ManifestUploadError(message)

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="soren-manifests-") as tmp:
        for entry in entries:
            if entry.content_bytes is not None:
                local_path = Path(tmp) / "artifact_hashes.json"
                local_path.write_bytes(entry.content_bytes)
            elif entry.source_path is not None:
                local_path = entry.source_path
            else:  # pragma: no cover - collect_bundle always sets one of the two
                raise ManifestUploadError(f"Bundle entry has no local file: {entry.repo_path}")
            command = build_upload_command(local_path, entry.repo_path, repo=repo)
            completed = runner.run(command)
            record = {
                "command": redact_command(command),
                "returncode": completed.returncode,
                "stdout": redact_text(completed.stdout),
                "stderr": redact_text(completed.stderr),
                "repo_path": entry.repo_path,
                "sha256": entry.sha256,
                "size": entry.size,
            }
            results.append(record)
            if completed.returncode != 0:
                detail = record["stderr"].strip() or record["stdout"].strip() or "no output"
                raise ManifestUploadError(
                    f"Upload failed with exit code {completed.returncode}: "
                    f"{' '.join(redact_command(command))}: {detail}"
                )
    return {
        "executed": True,
        "repo": repo,
        "files": [entry.to_dict() for entry in entries],
        "commands": [record["command"] for record in results],
        "results": results,
    }


def run_manifest_upload(
    root: Path,
    *,
    execute: bool,
    runner: CommandRunner,
    repo: str = DATASET_REPO,
    out: Callable[[str], None] = print,
) -> dict:
    entries = collect_bundle(root)
    return upload_bundle(entries, execute=execute, runner=runner, repo=repo, out=out)


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner | None = None,
    root: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=DATASET_REPO,
        help=f"Target dataset repo (default: {DATASET_REPO})",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Repository root (default: parent of this script's directory)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually upload (default: print the plan and per-file SHA-256 only)",
    )
    args = parser.parse_args(argv)

    repo_root = (
        Path(args.root)
        if args.root is not None
        else (Path(root) if root is not None else Path(__file__).resolve().parent.parent)
    )
    try:
        run_manifest_upload(
            repo_root,
            execute=args.execute,
            runner=runner if runner is not None else SubprocessRunner(),
            repo=args.repo,
        )
    except ManifestUploadError as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: {redact_text(str(exc))}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
