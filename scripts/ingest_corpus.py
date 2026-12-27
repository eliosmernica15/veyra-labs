#!/usr/bin/env python3
"""Stream a licensed-corpus candidate into Soren training shards (WP49).

Dry-run by default: nothing is downloaded and nothing is uploaded unless
``--execute`` is passed. Unverified-license entries are refused unless the
operator passes ``--i-confirm-review <review-ref>``; the refusal and the review
reference are recorded in every manifest this script writes.

Shards are ``.txt`` files uploaded to the private HF dataset repo under
``corpora/<key>/``; the dataset manifest (schema soren.dataset_manifest.v1,
via ml.data.soren_dataset_manifest) lands as ``corpora/<key>/manifest.json``.
Withdrawn documents (ml.data.withdrawal) are filtered before writing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.data.corpus_sources import CORPUS_SOURCES as CORPUS_CATALOG, CorpusSource  # noqa: E402
from ml.data.withdrawal import WithdrawalLedger  # noqa: E402

MAX_BYTES_DEFAULT = 50_000_000


class CorpusRunner(Protocol):
    def run(self, command: list[str]) -> Any: ...


class RecordingRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, command: list[str]) -> Any:
        self.calls.append(list(command))
        return {"returncode": 0, "stdout": "", "stderr": ""}


class SubprocessRunner:
    def run(self, command: list[str]) -> Any:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        return {"returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _document_hash(text: str) -> str:
    normalized = " ".join(text.split()).strip()
    return _sha256_text(normalized)


def _text_of(record: Mapping[str, Any], fields: tuple[str, ...]) -> str | None:
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def iter_filtered_records(
    source: CorpusSource,
    records: Iterable[Mapping[str, Any]],
    *,
    ledger: WithdrawalLedger | None,
    max_bytes: int,
    min_chars: int = 200,
) -> tuple[list[str], dict[str, int]]:
    stats = {"seen": 0, "kept": 0, "short": 0, "duplicate": 0, "withdrawn": 0, "bytes": 0}
    seen: set[str] = set()
    texts: list[str] = []
    for record in records:
        stats["seen"] += 1
        text = _text_of(record, source.text_fields)
        if text is None or len(text) < min_chars:
            stats["short"] += 1
            continue
        digest = _document_hash(text)
        if digest in seen:
            stats["duplicate"] += 1
            continue
        if ledger is not None and ledger.is_withdrawn(digest):
            stats["withdrawn"] += 1
            continue
        encoded = len(text.encode("utf-8", errors="replace"))
        if stats["bytes"] + encoded > max_bytes:
            break
        seen.add(digest)
        texts.append(text)
        stats["kept"] += 1
        stats["bytes"] += encoded
    return texts, stats


def build_shards(source: CorpusSource, texts: list[str], out_dir: Path, *, shard_bytes: int = 10_000_000) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    current: list[str] = []
    size = 0
    index = 0
    for text in texts:
        encoded = len(text.encode("utf-8", errors="replace")) + 2
        if current and size + encoded > shard_bytes:
            path = out_dir / f"shard-{index:04d}.txt"
            path.write_text("\n\n".join(current), encoding="utf-8")
            shards.append(path)
            index += 1
            current, size = [], 0
        current.append(text)
        size += encoded
    if current:
        path = out_dir / f"shard-{index:04d}.txt"
        path.write_text("\n\n".join(current), encoding="utf-8")
        shards.append(path)
    return shards


def upload_shards(shards: list[Path], source: CorpusSource, manifest: Mapping[str, Any],
                  out_dir: Path, *, runner: CorpusRunner, execute: bool) -> list[list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    commands: list[list[str]] = []
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(dict(manifest), indent=2, sort_keys=True), encoding="utf-8")
    targets = [(p, f"corpora/{source.key}/{p.name}") for p in shards] + [(manifest_path, f"corpora/{source.key}/manifest.json")]
    for local, remote in targets:
        if local.stat().st_size > 10_000_000:
            raise ValueError(f"refusing to upload oversized file {local} ({local.stat().st_size} bytes > 10 MB)")
        cmd = ["hf", "upload", "eliosmernica15/soren-datasets", str(local), remote, "--repo-type", "dataset"]
        commands.append(cmd)
        if execute:
            result = runner.run(cmd)
            if int(result.get("returncode", 0)) != 0:
                raise RuntimeError(f"upload failed for {remote}: {result.get('stderr', '')[:200]}")
    return commands


def main(argv: list[str] | None = None, *, runner: CorpusRunner | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="corpus catalog key")
    parser.add_argument("--execute", action="store_true", help="actually stream + upload (default: plan only)")
    parser.add_argument("--i-confirm-review", default="", help="review reference confirming license review (required for unverified sources)")
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES_DEFAULT)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--ledger", default="", help="withdrawal ledger JSONL (optional)")
    args = parser.parse_args(argv)

    source = next((s for s in CORPUS_CATALOG if s.key == args.source), None)
    if source is None:
        print(f"error: unknown corpus key {args.source!r}; choices: {[s.key for s in CORPUS_CATALOG]}", file=sys.stderr)
        return 2
    if not source.license_verified and not args.i_confirm_review.strip():
        print(f"error: source {source.key!r} is license-unverified; pass --i-confirm-review <review-ref> "
              f"only after a recorded human license review (license claimed: {source.license})", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir) if args.out_dir else Path.cwd() / f"corpus-{source.key}"
    print(f"[plan] source={source.key} dataset={source.hf_dataset_id}@{source.revision} "
          f"license={source.license} verified={source.license_verified} max_bytes={args.max_bytes} execute={args.execute}")

    ledger = WithdrawalLedger(Path(args.ledger)) if args.ledger else None
    if args.execute:
        from datasets import load_dataset  # type: ignore

        stream = load_dataset(source.hf_dataset_id, source.config, split=source.split, streaming=True,
                              revision=source.revision)
        texts, stats = iter_filtered_records(source, stream, ledger=ledger, max_bytes=args.max_bytes)
    else:
        texts, stats = [], {"seen": 0, "kept": 0, "short": 0, "duplicate": 0, "withdrawn": 0, "bytes": 0}
        print("[dry-run] no records streamed until --execute")
    print("stats:", stats)

    shards = build_shards(source, texts, out_dir) if texts else []
    sources = [{
        "uri": f"hf://datasets/{source.hf_dataset_id}@{source.revision}",
        "license": source.license,
        "sha256": _sha256_text(source.hf_dataset_id + "@" + source.revision),
    }]
    manifest = {
        "schema": "soren.dataset_manifest.v1",
        "dataset_id": source.key,
        "revision": source.revision,
        "license_review_ref": args.i_confirm_review.strip(),
        "license_verified": bool(source.license_verified),
        "sources": sources,
        "stats": stats,
        "shards": [p.name for p in shards],
    }
    commands = upload_shards(shards, source, manifest, out_dir,
                             runner=runner if runner is not None else SubprocessRunner(),
                             execute=args.execute)
    for cmd in commands:
        print(("[execute] " if args.execute else "[dry-run] ") + " ".join(cmd))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

