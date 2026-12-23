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
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

STATUSES = ("discovered", "under_review", "rights_approved", "technically_compatible",
            "download_approved", "downloaded", "loaded", "validated", "deployed",
            "rejected", "deprecated")

# Release aliases are kept separate from the lifecycle status of a record.
ALIASES = ("latest_release", "best_release", "default_release")
_ALIAS_STATUSES = frozenset({"validated", "deployed"})

# A record may only be deployed with real release provenance, never placeholders.
DEPLOY_REQUIRED_FIELDS = ("artifact_manifest_sha256", "tokenizer_sha256", "source_commit",
                         "training_run_id", "dataset_manifest_sha256", "license_evidence",
                         "evaluation_report")
_PLACEHOLDER_VALUES = frozenset({"", "unknown", "n/a", "na", "none", "null", "todo", "tbd",
                                "placeholder", "unpinned", "pending", "-"})


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _PLACEHOLDER_VALUES
    return False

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
    # Soren release provenance (optional; defaults keep pre-Soren records loadable).
    family: str = ""
    parameter_count_total: int = 0
    parameter_count_active: Optional[int] = None
    tokenizer_id: str = ""
    training_run_id: str = ""
    dataset_manifest_sha256: str = ""
    source_commit: str = ""
    hub_repo: str = ""
    hub_revision: str = ""
    artifact_manifest_sha256: str = ""
    license_evidence: str = ""
    evaluation_report: str = ""
    is_latest: bool = False
    is_default: bool = False
    frontier_qualified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    def __init__(self, db_path: Path = Path("ml/registry/data/models.json"),
                 audit_path: Path = Path("ml/registry/data/transitions.jsonl"),
                 alias_path: Optional[Path] = None,
                 alias_audit_path: Optional[Path] = None):
        self.db_path = Path(db_path)
        self.audit_path = Path(audit_path)
        self.records: Dict[str, ModelRecord] = {}
        self._load()
        alias_file = Path(alias_path) if alias_path is not None else self.db_path.parent / "aliases.json"
        alias_audit = (Path(alias_audit_path) if alias_audit_path is not None
                       else alias_file.with_name(alias_file.stem + "_transitions.jsonl"))
        self.aliases = AliasStore(alias_file, audit_path=alias_audit, registry=self)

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
        if record.status == "deployed":
            self._check_deploy_ready(record)
        if existing and existing.status != record.status:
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

    @staticmethod
    def _check_deploy_ready(record: ModelRecord) -> None:
        missing = [name for name in DEPLOY_REQUIRED_FIELDS
                   if _is_placeholder(getattr(record, name, None))]
        if missing:
            raise ValueError(
                f"cannot deploy {record.model_id!r}: missing required release provenance "
                f"({', '.join(missing)}); fill these fields before transitioning to 'deployed'")

    def transition(self, model_id: str, new_status: str, reason: str = "") -> ModelRecord:
        rec = self.get(model_id)
        if rec is None:
            raise KeyError(f"unknown model {model_id}")
        self._check_transition(rec.status, new_status)
        if new_status == "deployed":
            self._check_deploy_ready(rec)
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


class AliasStore:
    """Release aliases (latest/best/default) kept separate from the lifecycle.

    Aliases live in their own JSON document, are written atomically (temporary
    file + os.replace), audit-logged to JSONL, and may only point at records
    that reached the validated or deployed lifecycle states. Each alias is
    independent and keeps a history stack so a previous value can be restored
    with rollback().
    """

    def __init__(self, path: Path, audit_path: Optional[Path] = None,
                 registry: Optional["ModelRegistry"] = None):
        self.path = Path(path)
        self.audit_path = (Path(audit_path) if audit_path is not None
                           else self.path.with_name(self.path.stem + "_transitions.jsonl"))
        self.registry = registry
        self.aliases: Dict[str, str] = {}
        self.history: Dict[str, List[str]] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.aliases = {str(k): str(v) for k, v in (data.get("aliases") or {}).items()}
        self.history = {str(k): [str(v) for v in values]
                        for k, values in (data.get("history") or {}).items()}

    @staticmethod
    def _payload(aliases: Dict[str, str], history: Dict[str, List[str]]) -> Dict[str, Any]:
        return {"schema_version": 1, "updated_at": time.time(),
                "aliases": dict(aliases),
                "history": {k: list(v) for k, v in history.items()}}

    def _save(self, aliases: Dict[str, str], history: Dict[str, List[str]]) -> None:
        """Stage to a temporary file, then atomically replace the target.

        Caller-visible state is only updated after this succeeds.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp",
                                       dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self._payload(aliases, history), indent=2, sort_keys=True))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _audit(self, action: str, alias: str, old: str, new: str, reason: str) -> None:
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.time(), "action": action, "alias": alias,
                 "from": old, "to": new, "reason": reason}
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    @staticmethod
    def _check_alias(alias: str) -> None:
        if alias not in ALIASES:
            raise ValueError(f"unknown alias {alias!r}; must be one of {ALIASES}")

    def _require_record(self, model_id: str) -> ModelRecord:
        if self.registry is None:
            raise RuntimeError("alias store has no registry attached; cannot validate lifecycle status")
        rec = self.registry.get(model_id)
        if rec is None:
            raise KeyError(f"unknown model {model_id!r}")
        if rec.status not in _ALIAS_STATUSES:
            raise ValueError(
                f"alias may only point to validated/deployed models; "
                f"{model_id!r} is {rec.status!r}")
        return rec

    def get(self, alias: str) -> Optional[str]:
        self._check_alias(alias)
        return self.aliases.get(alias)

    def snapshot(self) -> Dict[str, Optional[str]]:
        return {alias: self.aliases.get(alias) for alias in ALIASES}

    def history_for(self, alias: str) -> List[str]:
        self._check_alias(alias)
        return list(self.history.get(alias) or [])

    def set(self, alias: str, model_id: str, reason: str = "") -> str:
        self._check_alias(alias)
        self._require_record(model_id)
        with self._lock:
            old = self.aliases.get(alias, "")
            if old == model_id:
                return model_id
            new_aliases = dict(self.aliases)
            new_history = {k: list(v) for k, v in self.history.items()}
            if old:
                new_history.setdefault(alias, []).append(old)
            new_aliases[alias] = model_id
            self._save(new_aliases, new_history)
            self.aliases, self.history = new_aliases, new_history
            self._audit("set", alias, old, model_id, reason)
        return model_id

    def rollback(self, alias: str, reason: str = "rollback") -> str:
        self._check_alias(alias)
        with self._lock:
            stack = self.history.get(alias) or []
            if not stack:
                raise ValueError(f"no previous value recorded for alias {alias!r}")
            previous = stack[-1]
            self._require_record(previous)  # never roll back onto a non-release record
            current = self.aliases.get(alias, "")
            new_aliases = dict(self.aliases)
            new_history = {k: list(v) for k, v in self.history.items()}
            new_history[alias] = stack[:-1]
            if not new_history[alias]:
                del new_history[alias]
            new_aliases[alias] = previous
            self._save(new_aliases, new_history)
            self.aliases, self.history = new_aliases, new_history
            self._audit("rollback", alias, current, previous, reason)
        return previous


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
