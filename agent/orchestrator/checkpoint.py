"""Opt-in immutable JSON checkpoints for orchestrator state.

Each save creates a new exclusive file; it never overwrites a prior snapshot.
The SHA-256 detects accidental corruption, not malicious tampering. Loading
never executes or approves actions. Resume must be an explicit caller action;
approval steps are always re-requested and no receipts are persisted here.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any


class PlanCheckpointStore:
    def __init__(self, directory: Path | str):
        self.directory = Path(directory)

    @staticmethod
    def _canonical(plan: dict[str, Any]) -> bytes:
        return json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()

    def save(self, plan: Any) -> str:
        from ml.memory.store import _SECRET_RE
        plan.topological_order()  # validate graph before persistence
        data = plan.to_dict()
        raw = self._canonical(data)
        if len(raw) > 1_000_000:
            raise ValueError("plan checkpoint exceeds 1 MB")
        if _SECRET_RE.search(raw.decode()):
            raise ValueError("refusing to checkpoint apparent secrets")
        payload = {"schema_version": 1, "sha256": hashlib.sha256(raw).hexdigest(), "plan": data}
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        name = uuid.uuid4().hex + ".json"
        path = self.directory / name
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        fd = os.open(path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, sort_keys=True, ensure_ascii=True, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
        return name

    def load(self, name: str):
        from agent.orchestrator.orchestrator import Plan
        if not re.fullmatch(r"[0-9a-f]{32}\.json", name):
            raise ValueError("invalid checkpoint identifier")
        path = self.directory / name
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
        with os.fdopen(fd, "rb") as fh:
            data = fh.read(1_100_001)
        if len(data) > 1_100_000:
            raise ValueError("checkpoint exceeds size limit")
        try:
            envelope = json.loads(data)
            if not isinstance(envelope, dict) or envelope.get("schema_version") != 1 or not isinstance(envelope.get("plan"), dict):
                raise ValueError("invalid checkpoint schema")
            actual = hashlib.sha256(self._canonical(envelope["plan"])).hexdigest()
            if not hmac.compare_digest(actual, str(envelope.get("sha256", ""))):
                raise ValueError("checkpoint checksum mismatch")
            return Plan.from_dict(envelope["plan"])
        except (TypeError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError("invalid checkpoint") from exc
