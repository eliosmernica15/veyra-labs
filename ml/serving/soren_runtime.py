#!/usr/bin/env python3
"""Soren serving runtime: release resolution, backend selection, provenance.

The runtime is the only place that turns a registry release into a serving
backend. It resolves the selected release from an explicit ID or from the
alias store, refuses anything that is not validated/deployed and licensed,
and records which route answered (native Soren vs a routed specialist) plus
the teacher/derivative lineage declared by the registry record.

Nothing here scans the filesystem for checkpoints or invents a release: an
unset alias, an unvalidated record or a missing license is a hard refusal.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
)

from ml.registry.registry import ModelRecord, ModelRegistry
from ml.serving.backends import (
    ModelBackend,
    ModelMetadata,
    SELECTABLE_STATUSES,
    metadata_from_record,
)
from ml.serving.native_veyra import NativeVeyraBackend

if TYPE_CHECKING:  # avoid importing the whole router (and its tool stack) at runtime
    from ml.model_router.router import RouteDecision

_PLACEHOLDER_VALUES = frozenset(
    {
        "",
        "unknown",
        "n/a",
        "na",
        "none",
        "null",
        "todo",
        "tbd",
        "placeholder",
        "unpinned",
        "pending",
        "-",
    }
)

_ORIGIN_ROUTES = {
    "native_soren": "native",
    "routed_specialist": "routed_specialist",
    "tool": "tool",
    "retrieval": "retrieval",
    "none": "none",
}


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _PLACEHOLDER_VALUES
    return False


class ReleaseRefusedError(PermissionError):
    """A release may not be served (unknown, unvalidated or unlicensed)."""


@dataclass(frozen=True)
class RouteProvenance:
    """Who answered a request and what lineage backs it."""

    route: str  # native | routed_specialist | tool | retrieval | none
    origin: str
    model_id: Optional[str] = None
    lineage: Tuple[str, ...] = ()
    is_remote: bool = False
    provenance: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "route": self.route,
            "origin": self.origin,
            "model_id": self.model_id,
            "lineage": list(self.lineage),
            "is_remote": self.is_remote,
            "provenance": self.provenance,
        }


@dataclass(frozen=True)
class CatalogRelease:
    """One registry record projected for the serving catalog."""

    model_id: str
    display_name: str
    status: str
    origin: str
    metadata: ModelMetadata
    aliases: Tuple[str, ...] = ()
    refusal: Optional[str] = None

    @property
    def selectable(self) -> bool:
        return self.refusal is None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "status": self.status,
            "origin": self.origin,
            "aliases": list(self.aliases),
            "selectable": self.selectable,
            "refusal": self.refusal,
            "metadata": {
                "source": self.metadata.source,
                "revision": self.metadata.revision,
                "architecture": self.metadata.architecture,
                "context_length": self.metadata.context_length,
                "parameter_count": self.metadata.parameter_count,
                "artifact_manifest": dict(self.metadata.artifact_manifest),
                "artifact_manifest_sha256": self.metadata.artifact_manifest_sha256(),
                "license": self.metadata.license,
                "is_local": self.metadata.is_local,
            },
        }


def _lineage_for(record: ModelRecord) -> Tuple[str, ...]:
    """Declared lineage entries: origin/family plus teacher/derivative evidence."""
    entries: List[str] = []
    if record.origin:
        entries.append(f"origin:{record.origin}")
    if record.family:
        entries.append(f"family:{record.family}")
    evidence = record.evaluation_results if isinstance(record.evaluation_results, dict) else {}
    for key in ("teacher_provenance", "teacher", "derivative_of", "lineage"):
        value = evidence.get(key)
        if isinstance(value, str) and value.strip():
            entries.append(value.strip())
        elif isinstance(value, (list, tuple)):
            entries.extend(str(item).strip() for item in value if str(item).strip())
    entries.extend(str(dep).strip() for dep in record.dependencies if str(dep).strip())
    seen: set[str] = set()
    lineage: List[str] = []
    for entry in entries:
        if entry and entry not in seen:
            seen.add(entry)
            lineage.append(entry)
    return tuple(lineage)


def default_backend_factory(record: ModelRecord) -> ModelBackend:
    """Build the native backend for a veyra-native registry release."""
    if record.origin != "veyra-native":
        raise ReleaseRefusedError(
            f"release {record.model_id!r} is not a native Veyra/Soren record"
        )
    return NativeVeyraBackend.from_record(record)


class SorenRuntime:
    """Registry-backed release resolution for the Soren serving layer."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        *,
        backend_factory: Optional[Callable[[ModelRecord], ModelBackend]] = None,
        default_alias: str = "default_release",
    ) -> None:
        self._registry = registry if registry is not None else ModelRegistry()
        self._backend_factory = backend_factory or default_backend_factory
        self._default_alias = default_alias
        self._backends: Dict[str, ModelBackend] = {}
        self._route_log: List[Dict[str, Any]] = []

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def default_alias(self) -> str:
        return self._default_alias

    @property
    def route_log(self) -> List[Dict[str, Any]]:
        return [dict(entry) for entry in self._route_log]

    @staticmethod
    def refusal_reason(record: ModelRecord) -> Optional[str]:
        """Why a release may not be served, or ``None`` when it may."""
        if record.status not in SELECTABLE_STATUSES:
            return f"registry status {record.status!r} is not validated or deployed"
        if _is_placeholder(record.license) and _is_placeholder(record.license_evidence):
            return "no license or license evidence is recorded"
        return None

    def resolve_release(
        self, release_id: Optional[str] = None, *, alias: Optional[str] = None
    ) -> ModelRecord:
        """Resolve a release from an explicit ID or the alias store, then gate it."""
        if release_id is None:
            alias_name = alias or self._default_alias
            release_id = self._registry.aliases.get(alias_name)
            if not release_id:
                raise ReleaseRefusedError(
                    f"no release id given and registry alias {alias_name!r} is unset"
                )
        record = self._registry.get(release_id)
        if record is None:
            raise ReleaseRefusedError(f"unknown release {release_id!r}")
        reason = self.refusal_reason(record)
        if reason is not None:
            raise ReleaseRefusedError(f"release {release_id!r} refused: {reason}")
        return record

    def catalog(self) -> List[CatalogRelease]:
        """Every registry record with its refusal reason and current aliases."""
        aliases_by_model: Dict[str, List[str]] = {}
        for alias, model_id in self._registry.aliases.snapshot().items():
            if model_id:
                aliases_by_model.setdefault(model_id, []).append(alias)
        releases: List[CatalogRelease] = []
        for record in self._registry.list_models():
            releases.append(
                CatalogRelease(
                    model_id=record.model_id,
                    display_name=record.name or record.model_id,
                    status=record.status,
                    origin=record.origin,
                    metadata=metadata_from_record(record),
                    aliases=tuple(sorted(aliases_by_model.get(record.model_id, ()))),
                    refusal=self.refusal_reason(record),
                )
            )
        return releases

    def backend_for(
        self,
        release_id: Optional[str] = None,
        *,
        alias: Optional[str] = None,
        load: bool = True,
    ) -> ModelBackend:
        """Return (and optionally load) the backend for a serveable release."""
        record = self.resolve_release(release_id, alias=alias)
        backend = self._backends.get(record.model_id)
        if backend is None:
            backend = self._backend_factory(record)
            if not isinstance(backend, ModelBackend):
                raise TypeError(
                    f"backend for {record.model_id!r} does not implement the serving protocol"
                )
            if backend.metadata.model_id != record.model_id:
                raise ValueError(
                    "backend metadata model_id does not match the registry release"
                )
            self._backends[record.model_id] = backend
        if load and not backend.loaded:
            backend.load()
        return backend

    def detach_backend(self, release_id: str) -> Optional[ModelBackend]:
        return self._backends.pop(release_id, None)

    def unload_all(self) -> None:
        for backend in list(self._backends.values()):
            backend.unload()
        self._backends.clear()

    def provenance_for(
        self, decision: "RouteDecision", *, record_route: bool = True
    ) -> RouteProvenance:
        """Project a router decision into recorded serving provenance."""
        origin = str(getattr(decision, "origin", "none"))
        model_id = getattr(decision, "selected_backend", None)
        lineage: Tuple[str, ...] = ()
        if model_id:
            record = self._registry.get(str(model_id))
            if record is not None:
                lineage = _lineage_for(record)
        provenance = RouteProvenance(
            route=_ORIGIN_ROUTES.get(origin, "none"),
            origin=origin,
            model_id=model_id,
            lineage=lineage,
            is_remote=bool(getattr(decision, "is_remote", False)),
            provenance=str(getattr(decision, "provenance", "")),
        )
        if record_route:
            self._route_log.append({"ts": time.time(), **provenance.to_dict()})
        return provenance


__all__ = [
    "CatalogRelease",
    "ReleaseRefusedError",
    "RouteProvenance",
    "SorenRuntime",
    "default_backend_factory",
]
