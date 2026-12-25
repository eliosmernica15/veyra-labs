#!/usr/bin/env python3
"""Soren "do not train" / deletion-and-withdrawal workflow (WP34).

A withdrawal request binds a document's normalized content SHA-256 (or a
verified source digest) to a reason, requester, timestamp and status. Requests
are kept in an append-only, canonical JSONL audit log; active requests form the
denylist that blocks dataset creation and training.

Safety rules:

* A request without a valid lowercase hex SHA-256, a real reason, a source id
  or a requester is refused - nothing is appended to the ledger.
* This module never deletes, edits or moves source files. Removing derived
  artifacts and source files is always an explicit operator action.
* The audit log is atomic: each append writes the full canonical JSONL to a
  temporary file in the same directory, fsyncs it and ``os.replace``s it, so a
  crash cannot leave a half-written line or a truncated ledger.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Iterable, Mapping

REQUEST_SCHEMA = "soren.withdrawal_request.v1"
AUDIT_SCHEMA = "soren.withdrawal_audit.v1"
FILTER_REPORT_SCHEMA = "soren.withdrawal_filter_report.v1"

ACTIVE_STATUS = "active"
REVOKED_STATUS = "revoked"
VALID_STATUSES = frozenset({ACTIVE_STATUS, REVOKED_STATUS})

_SHA256_HEX = re.compile(r"[a-f0-9]{64}\Z")
_PLACEHOLDER = re.compile(r"^<.*>$|^(unknown|tbd|todo|n/?a|none)$", re.IGNORECASE)
_REQUEST_KEYS = frozenset({
    "schema", "document_sha256", "source_id", "reason", "requester", "timestamp", "status",
})


# ---------------------------------------------------------------------------
# Canonical JSON and validation helpers
# ---------------------------------------------------------------------------


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical UTF-8 JSON: sorted keys, no insignificant whitespace, no NaN."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase hex SHA-256, got {value!r}")
    return value


def _require_identity(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is required")
    if _PLACEHOLDER.match(text):
        raise ValueError(f"{name} must not be a placeholder ({text!r})")
    return text


def _normalize_text(text: str) -> str:
    """Normalization used by ``ml/data/corpus_registry.py`` for content hashes."""
    return " ".join(text.split()).casefold()


def normalized_content_sha256(text: str) -> str:
    """SHA-256 of whitespace-normalized, casefolded document text."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return _sha256_bytes(_normalize_text(text).encode("utf-8"))


def _validate_timestamp(value: Any) -> str:
    text = _require_identity(value, "timestamp")
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"timestamp must be ISO-8601, got {text!r}") from exc
    return text


def _validate_record(record: Any) -> dict[str, str]:
    if not isinstance(record, Mapping):
        raise ValueError(f"ledger entry must be an object, got {type(record).__name__}")
    unknown = sorted(set(record) - _REQUEST_KEYS)
    missing = sorted(_REQUEST_KEYS - set(record))
    if unknown:
        raise ValueError(f"ledger entry has unknown fields: {', '.join(map(str, unknown))}")
    if missing:
        raise ValueError(f"ledger entry is missing fields: {', '.join(missing)}")
    if record["schema"] != REQUEST_SCHEMA:
        raise ValueError(f"unsupported withdrawal request schema: {record['schema']!r}")
    status = str(record["status"])
    if status not in VALID_STATUSES:
        raise ValueError(
            f"status must be one of {sorted(VALID_STATUSES)}, got {record['status']!r}"
        )
    return {
        "schema": REQUEST_SCHEMA,
        "document_sha256": _require_sha256(record["document_sha256"], "document_sha256"),
        "source_id": _require_identity(record["source_id"], "source_id"),
        "reason": _require_identity(record["reason"], "reason"),
        "requester": _require_identity(record["requester"], "requester"),
        "timestamp": _validate_timestamp(record["timestamp"]),
        "status": status,
    }


def _canonical_jsonl_bytes(records: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical_json_bytes(record) + b"\n" for record in records)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Replace ``path`` atomically with ``payload`` (fsynced before replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Withdrawal ledger
# ---------------------------------------------------------------------------


class WithdrawalLedger:
    """Append-only JSONL audit log of withdrawal requests and their denylist.

    ``status='active'`` means the hash is denied (do not train); ``revoked``
    cancels a request while preserving the audit trail. No file is ever deleted
    by this class.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._records: list[dict[str, str]] = []
        self.load()

    def _read_records(self) -> list[dict[str, str]]:
        """Read and validate the whole audit log from disk (caller holds the lock)."""
        if not self.path.exists():
            return []
        raw = self.path.read_bytes()
        records: list[dict[str, str]] = []
        if raw:
            if not raw.endswith(b"\n"):
                raise ValueError(f"withdrawal ledger {self.path} does not end with a newline")
            for line_number, line in enumerate(raw.splitlines(), 1):
                try:
                    parsed = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"withdrawal ledger {self.path}:{line_number} is not valid UTF-8 JSON: {exc}"
                    ) from exc
                record = _validate_record(parsed)
                if canonical_json_bytes(record) != line:
                    raise ValueError(
                        f"withdrawal ledger {self.path}:{line_number} is not in canonical form"
                    )
                records.append(record)
        return records

    def load(self) -> list[dict[str, str]]:
        """Re-read and validate the whole audit log; return a copy of its records."""
        with self._lock:
            self._records = self._read_records()
            return self.records

    @property
    def records(self) -> list[dict[str, str]]:
        """Defensive copy of all requests in append order."""
        return [dict(record) for record in self._records]

    @property
    def denylist(self) -> frozenset[str]:
        """SHA-256 values denied by the latest request for each hash.

        The most recent request for a hash wins, so recording a ``revoked``
        entry cancels an earlier ``active`` withdrawal while keeping both in
        the audit log.
        """
        latest: dict[str, str] = {}
        for record in self._records:
            latest[record["document_sha256"]] = record["status"]
        return frozenset(
            digest for digest, status in latest.items() if status == ACTIVE_STATUS
        )

    def record_request(
        self,
        document_sha256: str,
        *,
        source_id: str,
        reason: str,
        requester: str,
        timestamp: str | None = None,
        status: str = ACTIVE_STATUS,
    ) -> dict[str, str]:
        """Validate and atomically append a withdrawal request; return the entry.

        Raises ``ValueError`` when the SHA-256, reason, source id, requester,
        timestamp or status is missing/invalid. Never touches source files.
        """
        stamp = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry = _validate_record({
            "schema": REQUEST_SCHEMA,
            "document_sha256": document_sha256,
            "source_id": source_id,
            "reason": reason,
            "requester": requester,
            "timestamp": stamp,
            "status": status,
        })
        with self._lock:
            current = self.path.read_bytes() if self.path.exists() else b""
            expected = _canonical_jsonl_bytes(self._records)
            if current != expected:
                # Another process appended to the audit log: reload before writing.
                self._records = self._read_records()
                current = self.path.read_bytes() if self.path.exists() else b""
                expected = _canonical_jsonl_bytes(self._records)
                if current != expected:
                    raise RuntimeError(f"withdrawal ledger changed during append: {self.path}")
            _atomic_write_bytes(
                self.path, expected + canonical_json_bytes(entry) + b"\n"
            )
            self._records.append(entry)
        return dict(entry)

    def audit(self) -> dict[str, Any]:
        """Deterministic audit report (no wall-clock fields)."""
        payload = _canonical_jsonl_bytes(self._records)
        return {
            "schema": AUDIT_SCHEMA,
            "ledger_sha256": _sha256_bytes(payload),
            "request_count": len(self._records),
            "active_count": len(self.denylist),
            "denylist": sorted(self.denylist),
            "requests": self.records,
        }


# ---------------------------------------------------------------------------
# Denylist checks and dataset filtering
# ---------------------------------------------------------------------------


def document_sha256(document: Any, label: str = "document") -> str:
    """Resolve a document's content hash from an explicit field or its text."""
    if isinstance(document, str):
        return normalized_content_sha256(document)
    if isinstance(document, Mapping):
        for key in ("normalized_content_sha256", "content_sha256", "sha256"):
            if document.get(key) is not None:
                return _require_sha256(document[key], f"{label}.{key}")
        for key in ("text", "content"):
            if key in document:
                return normalized_content_sha256(str(document[key]))
        raise ValueError(f"{label} has no content hash or text field")
    raise TypeError(f"{label} must be a string or an object, got {type(document).__name__}")


def _deny_set(ledger: Any) -> frozenset[str]:
    if ledger is None:
        raise ValueError("a withdrawal ledger is required")
    deny = getattr(ledger, "denylist", None)
    if deny is None:
        raise TypeError("ledger must provide a denylist attribute")
    return frozenset(deny)


def check_denylist(documents: Iterable[Any], ledger: WithdrawalLedger) -> list[Any]:
    """Return the documents whose content hash is on the ledger's denylist.

    Accepts document objects with ``normalized_content_sha256`` (or
    ``content_sha256`` / ``sha256`` / ``text`` / ``content``) and plain strings.
    Returns offending records in input order; an empty list means clean. Run
    this before dataset creation and before training.
    """
    deny = _deny_set(ledger)
    if isinstance(documents, (str, bytes, Mapping)):
        raise TypeError(f"documents must be an iterable of documents, not {type(documents).__name__}")
    return [
        document for index, document in enumerate(documents)
        if document_sha256(document, f"documents[{index}]") in deny
    ]


def filter_withdrawn(
    dataset_payload: Mapping[str, Any],
    ledger: WithdrawalLedger,
) -> dict[str, Any]:
    """Return a copy of a dataset dict without withdrawn documents, plus a report.

    Documents are matched on ``normalized_content_sha256`` (computed from text
    when no hash field is present). ``filtered_dataset['manifest_sha256']`` is
    replaced by a digest over the surviving sorted document hashes so a stale
    manifest hash cannot be silently reused. If packed ``samples`` are present,
    ``rebuild_required`` is set: packed tensors mix documents and must be
    regenerated from the filtered corpus by the operator.
    """
    if not isinstance(dataset_payload, Mapping):
        raise TypeError(
            f"dataset_payload must be a mapping, got {type(dataset_payload).__name__}"
        )
    documents = dataset_payload.get("documents")
    if not isinstance(documents, (list, tuple)):
        raise ValueError("dataset_payload must contain a 'documents' list")

    deny = _deny_set(ledger)
    remaining: list[Any] = []
    removed_hashes: list[str] = []
    remaining_hashes: list[str] = []
    for index, document in enumerate(documents):
        digest = document_sha256(document, f"documents[{index}]")
        if digest in deny:
            removed_hashes.append(digest)
        else:
            remaining.append(document)
            remaining_hashes.append(digest)

    remaining_manifest_sha256 = _sha256_bytes(
        canonical_json_bytes(sorted(remaining_hashes))
    )
    filtered = dict(dataset_payload)
    filtered["documents"] = list(remaining)
    filtered["manifest_sha256"] = remaining_manifest_sha256

    audit_fn = getattr(ledger, "audit", None)
    ledger_sha256 = (
        audit_fn()["ledger_sha256"]
        if callable(audit_fn)
        else _sha256_bytes(canonical_json_bytes(sorted(deny)))
    )
    report = {
        "schema": FILTER_REPORT_SCHEMA,
        "removed_count": len(removed_hashes),
        "removed_sha256": sorted(removed_hashes),
        "remaining_document_count": len(remaining),
        "remaining_manifest_sha256": remaining_manifest_sha256,
        "ledger_sha256": ledger_sha256,
        "rebuild_required": bool("samples" in dataset_payload and removed_hashes),
        "filtered_dataset": filtered,
    }
    return report
