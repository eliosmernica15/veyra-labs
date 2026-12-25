#!/usr/bin/env python3
"""Soren withdrawal / "do not train" CLI (WP34).

Record a withdrawal request, check a dataset against the denylist, or produce a
filtered dataset copy. **Dry-run by default**: ``record`` and ``filter`` only
report what they would do unless ``--apply`` is passed. This CLI never deletes
source files; removing source files or derived artifacts is an explicit
operator action.

Examples::

    python scripts/withdraw_soren_data.py record \\
        --ledger datasets/soren/withdrawal_ledger.jsonl \\
        --sha256 <64-hex> --source-id corpus-a --reason "rights revoked" \\
        --requester legal@example.org          # dry-run, prints preview

    python scripts/withdraw_soren_data.py record ... --apply

    python scripts/withdraw_soren_data.py check --dataset datasets/processed/train.pt

    python scripts/withdraw_soren_data.py filter \\
        --dataset datasets/processed/train.pt --output datasets/processed/train_clean.pt
    python scripts/withdraw_soren_data.py filter ... --apply
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.data.withdrawal import (  # noqa: E402
    REQUEST_SCHEMA,
    WithdrawalLedger,
    _atomic_write_bytes,
    _validate_record,
    canonical_json_bytes,
    check_denylist,
    filter_withdrawn,
)

DEFAULT_LEDGER = Path("datasets/soren/withdrawal_ledger.jsonl")


def _load_dataset_payload(path: Path) -> dict[str, Any]:
    """Load a dataset dict from canonical JSON or a weights-only .pt artifact."""
    if not path.is_file():
        raise ValueError(f"dataset not found: {path}")
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"dataset {path} is not valid JSON: {exc}") from exc
    elif path.suffix.lower() == ".pt":
        from ml.data.serialization import load_dataset

        payload = load_dataset(path)
    else:
        raise ValueError(f"unsupported dataset format {path.suffix!r}; expected .json or .pt")
    if not isinstance(payload, dict):
        raise ValueError(f"dataset {path} must contain an object")
    return payload


def _documents_from_payload(payload: dict[str, Any], path: Path) -> list[Any]:
    documents = payload.get("documents")
    if documents is None and isinstance(payload, list):
        return payload
    if not isinstance(documents, (list, tuple)):
        raise ValueError(f"dataset {path} has no 'documents' list")
    return list(documents)


def _write_dataset_payload(payload: dict[str, Any], path: Path) -> None:
    if path.suffix.lower() == ".json":
        _atomic_write_bytes(path, canonical_json_bytes(payload) + b"\n")
    elif path.suffix.lower() == ".pt":
        from ml.data.serialization import save_dataset

        save_dataset(payload, path)
    else:
        raise ValueError(f"unsupported output format {path.suffix!r}; expected .json or .pt")


def _print_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record Soren withdrawals and enforce the do-not-train denylist (dry-run by default).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_ledger_argument(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--ledger",
            type=Path,
            default=DEFAULT_LEDGER,
            help=f"JSONL withdrawal ledger path (default: {DEFAULT_LEDGER.as_posix()})",
        )

    record = subparsers.add_parser("record", help="Validate and append a withdrawal request")
    add_ledger_argument(record)
    record.add_argument("--sha256", required=True, help="Lowercase hex SHA-256 of the withdrawn document/source")
    record.add_argument("--source-id", required=True, help="Identifier of the source or document")
    record.add_argument("--reason", required=True, help="Non-empty rights or privacy reason")
    record.add_argument("--requester", required=True, help="Person or team submitting the request")
    record.add_argument("--timestamp", default=None, help="Explicit ISO-8601 UTC timestamp (default: now)")
    record.add_argument("--status", default="active", help="active (deny) or revoked (cancel a request)")
    record.add_argument("--apply", action="store_true", help="Actually append to the ledger")

    check = subparsers.add_parser("check", help="Check a dataset or hash against the denylist (read-only)")
    add_ledger_argument(check)
    check.add_argument("--dataset", type=Path, default=None, help="Dataset .json or .pt file to check")
    check.add_argument("--document-hash", action="append", default=[], dest="document_hashes",
                       help="Additional document SHA-256 to check (repeatable)")

    filter_cmd = subparsers.add_parser("filter", help="Produce a filtered copy of a dataset without withdrawn documents")
    add_ledger_argument(filter_cmd)
    filter_cmd.add_argument("--dataset", type=Path, required=True, help="Dataset .json or .pt file")
    filter_cmd.add_argument("--output", type=Path, required=True, help="Destination for the filtered copy")
    filter_cmd.add_argument("--apply", action="store_true", help="Actually write the filtered copy")

    audit = subparsers.add_parser("audit", help="Print a deterministic ledger audit report (read-only)")
    add_ledger_argument(audit)
    return parser


def _cmd_record(args: argparse.Namespace) -> int:
    stamp = args.timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = _validate_record({
        "schema": REQUEST_SCHEMA,
        "document_sha256": args.sha256,
        "source_id": args.source_id,
        "reason": args.reason,
        "requester": args.requester,
        "timestamp": args.timestamp,
        "status": args.status,
    })
    ledger = WithdrawalLedger(args.ledger)
    if args.apply:
        entry = ledger.record_request(
            entry["document_sha256"],
            source_id=entry["source_id"],
            reason=entry["reason"],
            requester=entry["requester"],
            timestamp=entry["timestamp"],
            status=entry["status"],
        )
    _print_json({
        "action": "record",
        "dry_run": not args.apply,
        "ledger": args.ledger.as_posix(),
        "request": entry,
        "ledger_sha256": ledger.audit()["ledger_sha256"],
    })
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    ledger = WithdrawalLedger(args.ledger)
    documents: list[Any] = []
    if args.dataset is not None:
        documents.extend(_documents_from_payload(_load_dataset_payload(args.dataset), args.dataset))
    for digest in args.document_hashes:
        documents.append({"normalized_content_sha256": digest})
    offending = check_denylist(documents, ledger)
    offending_hashes = sorted(_doc_hash(doc) for doc in offending)
    _print_json({
        "action": "check",
        "dry_run": True,
        "clean": not offending,
        "checked_documents": len(documents),
        "offending_count": len(offending),
        "offending_sha256": offending_hashes,
        "ledger_sha256": ledger.audit()["ledger_sha256"],
    })
    return 1 if offending else 0


def _doc_hash(doc: Any) -> str:
    from ml.data.withdrawal import document_sha256

    return document_sha256(doc, "document")


def _cmd_filter(args: argparse.Namespace) -> int:
    ledger = WithdrawalLedger(args.ledger)
    payload = _load_dataset_payload(args.dataset)
    report = filter_withdrawn(payload, ledger)
    if args.apply:
        _write_dataset_payload(report["filtered_dataset"], args.output)
    summary = {key: value for key, value in report.items() if key != "filtered_dataset"}
    summary.update({
        "action": "filter",
        "dry_run": not args.apply,
        "dataset": args.dataset.as_posix(),
        "output": args.output.as_posix(),
    })
    _print_json(summary)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    _print_json(WithdrawalLedger(args.ledger).audit())
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "record": _cmd_record,
        "check": _cmd_check,
        "filter": _cmd_filter,
        "audit": _cmd_audit,
    }
    try:
        return handlers[args.command](args)
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
