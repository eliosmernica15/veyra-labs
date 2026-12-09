#!/usr/bin/env python3
"""Complete model registry (ASCEND-5 §19 / plan-2 §19).

Every model — native Veyra lineage, third-party foundations, specialists —
carries publisher, revision, license, hardware needs, capabilities and
hashes. Status transitions follow the lifecycle
discovered -> under review -> rights approved -> technically compatible ->
download approved -> downloaded -> loaded -> validated -> deployed
(with rejected/deprecated terminals) and are audit-logged to JSONL.
Lineage is explicit: inherited foundation weights are never relabelled
as independently trained Veyra weights.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

STATUSES = ("discovered", "under_review", "rights_approved", "technically_compatible",
            "download_approved", "downloaded", "loaded", "validated", "deployed",
            "rejected", "deprecated")

# forward-only transitions (plus any -> rejected/deprecated)
_NEXT = {s: {STATUSES[i + 1]} if i + 1 < len(STATUSES) - 2 else set() for i, s in enumerate(STATUSES[:9])}
_NEXT["discovered"] |= {"rejected"}
for _s in STATUSES[:9]:
    _NEXT[_s] |= {"rejected", "deprecated"}


@dataclass
class ModelRecord:
    model_id: str
    name: str
    publisher: str = ""
    url: str = ""
    revision: str = "unpinned"
    architecture: str = ""
    architecture_version: str = ""
    parameter_count: int = 0
    active_parameters: Optional[int] = None
    tokenizer: str = ""
    context_length: int = 0
    modalities: List[str] = field(default_factory=list)
    license: str = ""
    license_url: str = ""
    file_size_bytes: int = 0
    weight_format: str = ""
    quantization: str = "none"
    hardware_requirements: str = ""
    inference_runtime: str = ""
    fine_tuning_support: str = ""
    capabilities: List[str] = field(default_factory=list)
    evaluation_results: Dict[str, Any] = field(default_factory=dict)
    status: str = "discovered"
    local_path: str = ""
    sha256: str = ""
    tokenizer_sha256: str = ""
    dependencies: List[str] = field(default_factory=list)
    known_limitations: List[str] = field(default_factory=list)
    origin: str = "third-party"  # third-party | veyra-native | tool-assisted
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    def __init__(self, db_path: Path = Path("ml/registry/data/models.json"),
                 audit_path: Path = Path("ml/registry/data/transitions.jsonl")):
        self.db_path = Path(db_path)
        self.audit_path = Path(audit_path)
        self.records: Dict[str, ModelRecord] = {}
        self._load()

    def _load(self) -> None:
        if self.db_path.exists():
            data = json.loads(self.db_path.read_text())
            for item in data.get("models", []):
                rec = ModelRecord(**item)
                self.records[rec.model_id] = rec

    def save(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "updated_at": time.time(),
                   "models": [r.to_dict() for r in sorted(self.records.values(), key=lambda r: r.model_id)]}
        self.db_path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    def _audit(self, model_id: str, from_status: str, to_status: str, reason: str) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a") as fh:
            fh.write(json.dumps({"ts": time.time(), "model_id": model_id,
                                 "from": from_status, "to": to_status, "reason": reason}) + "\n")

    def register(self, record: ModelRecord) -> ModelRecord:
        if record.status not in STATUSES:
            raise ValueError(f"invalid status {record.status!r}; must be one of {STATUSES}")
        existing = self.records.get(record.model_id)
        if existing and existing.status != record.status:
            self._check_transition(existing.status, record.status)
            self._audit(record.model_id, existing.status, record.status, "register/update")
        record.updated_at = time.time()
        self.records[record.model_id] = record
        self.save()
        return record

    @staticmethod
    def _check_transition(old: str, new: str) -> None:
        if old == new:
            return
        if new not in _NEXT.get(old, set()):
            raise ValueError(f"invalid lifecycle transition {old} -> {new}")

    def transition(self, model_id: str, new_status: str, reason: str = "") -> ModelRecord:
        rec = self.get(model_id)
        if rec is None:
            raise KeyError(f"unknown model {model_id}")
        self._check_transition(rec.status, new_status)
        old = rec.status
        rec.status = new_status
        rec.updated_at = time.time()
        self._audit(model_id, old, new_status, reason)
        self.save()
        return rec

    def get(self, model_id: str) -> Optional[ModelRecord]:
        return self.records.get(model_id)

    def list_models(self, *, status: Optional[str] = None, capability: Optional[str] = None,
                    origin: Optional[str] = None) -> List[ModelRecord]:
        out = list(self.records.values())
        if status:
            out = [r for r in out if r.status == status]
        if capability:
            out = [r for r in out if capability in r.capabilities]
        if origin:
            out = [r for r in out if r.origin == origin]
        return sorted(out, key=lambda r: r.model_id)

    def attach_hashes(self, model_id: str, weight_path: Optional[Path] = None,
                      tokenizer_path: Optional[Path] = None) -> ModelRecord:
        rec = self.get(model_id)
        if rec is None:
            raise KeyError(model_id)
        if weight_path and Path(weight_path).exists():
            rec.sha256 = _sha256(Path(weight_path))
            rec.file_size_bytes = Path(weight_path).stat().st_size
            rec.local_path = str(weight_path)
        if tokenizer_path and Path(tokenizer_path).exists():
            rec.tokenizer_sha256 = _sha256(Path(tokenizer_path))
        rec.updated_at = time.time()
        self.save()
        return rec

    def summary(self) -> Dict[str, Any]:
        by_status: Dict[str, int] = {}
        by_origin: Dict[str, int] = {}
        for r in self.records.values():
            by_status[r.status] = by_status.get(r.status, 0) + 1
            by_origin[r.origin] = by_origin.get(r.origin, 0) + 1
        return {"total": len(self.records), "by_status": by_status, "by_origin": by_origin}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
