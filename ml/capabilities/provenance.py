"""Provenance and audit trail for assistant decisions."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class ProvenanceEvent:
    event_type: str
    payload: dict[str, Any]
    ts: float = field(default_factory=time.time)
    parent_hash: str = ""
    event_hash: str = ""

    def finalize(self, parent_hash: str = "") -> "ProvenanceEvent":
        self.parent_hash = parent_hash
        blob = json.dumps({
            "event_type": self.event_type,
            "payload": self.payload,
            "ts": self.ts,
            "parent_hash": parent_hash,
        }, sort_keys=True)
        self.event_hash = hashlib.sha256(blob.encode()).hexdigest()[:16]
        return self


class ProvenanceLog:
    def __init__(self, path: Path | None = None):
        self.path = path
        self.events: list[ProvenanceEvent] = []

    def record(self, event_type: str, **payload: Any) -> ProvenanceEvent:
        parent = self.events[-1].event_hash if self.events else ""
        ev = ProvenanceEvent(event_type=event_type, payload=payload).finalize(parent)
        self.events.append(ev)
        if self.path:
            self.save()
        return ev

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(asdict(e), sort_keys=True) for e in self.events]
        self.path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def load(self) -> None:
        if not self.path or not self.path.exists():
            return
        self.events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            self.events.append(ProvenanceEvent(**data))

    def verify_chain(self) -> bool:
        parent = ""
        for ev in self.events:
            expected = ProvenanceEvent(
                event_type=ev.event_type,
                payload=ev.payload,
                ts=ev.ts,
            ).finalize(parent).event_hash
            if ev.event_hash != expected or ev.parent_hash != parent:
                return False
            parent = ev.event_hash
        return True
