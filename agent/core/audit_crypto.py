#!/usr/bin/env python3
"""Agent framework: audit log with cryptographic hash chain and automatic secret redaction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, Optional

from agent.core.audit import AuditLogger
from agent.core.secret_redaction import SecretRedactor


class CryptographicAuditLogger(AuditLogger):
    """Extends AuditLogger with a SHA-256 cryptographic hash chain and secret redaction.

    Each entry includes the canonical hash of the previous entry and its own
    canonical content hash, detecting any insertion, deletion, or modification
    of historical entries. Secrets are redacted prior to hashing and disk write.
    """

    def __init__(self, log_path: Optional[Path] = None):
        if log_path is None:
            log_path = Path("agent/logs/audit_crypto.jsonl")
        super().__init__(log_path=log_path)
        self._redactor = SecretRedactor()
        self._previous_hash: Optional[str] = self._load_previous_hash()

    def _load_previous_hash(self) -> Optional[str]:
        if not self.log_path.exists():
            return None
        lines = self.log_path.read_text(encoding="utf-8").strip().split("\n")
        for line in reversed(lines):
            line = line.strip()
            if line:
                try:
                    entry = json.loads(line)
                    return entry.get("entry_hash")
                except Exception:
                    return hashlib.sha256(line.encode("utf-8")).hexdigest()
        return None

    @staticmethod
    def _compute_hash(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    @classmethod
    def _canonical_entry_hash(cls, entry_without_hash: Dict[str, Any]) -> str:
        entry_str = json.dumps(entry_without_hash, default=str)
        return cls._compute_hash(entry_str)

    def log(self, event: str, details: Optional[Dict[str, Any]] = None):
        safe_details = self._redactor.redact_dict(details or {})
        safe_event = self._redactor.redact_text(str(event))
        entry_data: Dict[str, Any] = {
            "timestamp_utc": time.time(),
            "event": safe_event,
            "details": safe_details,
            "previous_hash": self._previous_hash,
        }
        entry_hash = self._canonical_entry_hash(entry_data)
        entry_data["entry_hash"] = entry_hash
        self._previous_hash = entry_hash
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        final_str = json.dumps(entry_data, default=str)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(final_str + "\n")

    def verify_integrity(self) -> Dict[str, Any]:
        """Verify both chain linkage AND per-entry payload hash integrity."""
        result: Dict[str, Any] = {
            "audit_file_exists": self.log_path.exists(),
            "entry_count": 0,
            "integrity_check": "Phase 4 cryptographic verification active",
            "chain_valid": False,
            "broken_at": None,
            "last_hash": None,
            "tamper_protection": "Agent should not have write access to audit file during autonomous execution",
        }
        if not self.log_path.exists():
            result["integrity_check"] = "Audit file missing"
            return result
        raw_text = self.log_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            result["integrity_check"] = "Empty audit log"
            return result
        lines = raw_text.split("\n")
        entries = []
        for line in lines:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except Exception:
                    result["broken_at"] = len(entries)
                    result["integrity_check"] = "Corrupt entry detected (invalid JSON)"
                    return result
        result["entry_count"] = len(entries)
        if not entries:
            result["integrity_check"] = "Empty audit log"
            return result

        previous_entry_hash: Optional[str] = None
        for i, entry in enumerate(entries):
            prev_hash_in_entry = entry.get("previous_hash")
            entry_hash = entry.get("entry_hash")
            if not entry_hash:
                result["broken_at"] = i
                result["integrity_check"] = f"Missing entry_hash at entry {i}"
                return result

            # Recompute payload hash for entries written with the canonical fields
            reconstructed = {
                "timestamp_utc": entry.get("timestamp_utc"),
                "event": entry.get("event"),
                "details": entry.get("details", {}),
                "previous_hash": prev_hash_in_entry,
            }
            expected_entry_hash = self._canonical_entry_hash(reconstructed)
            if expected_entry_hash != entry_hash:
                result["broken_at"] = i
                result["integrity_check"] = f"Entry payload tampered at entry {i}"
                return result

            if i > 0 and prev_hash_in_entry != previous_entry_hash:
                result["broken_at"] = i
                result["integrity_check"] = (
                    f"Chain broken at entry {i}: expected previous hash {previous_entry_hash}, found {prev_hash_in_entry}"
                )
                return result
            previous_entry_hash = entry_hash

        result["chain_valid"] = True
        result["last_hash"] = previous_entry_hash
        result["integrity_check"] = "Audit chain verified (no deletion/modification detected)"
        return result

    def verify_integrity_simple(self) -> Dict[str, Any]:
        return self.verify_integrity()
