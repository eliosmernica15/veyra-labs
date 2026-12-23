#!/usr/bin/env python3
"""Registry-backed model catalog and inference backend contract for the /v1 API.

The catalog is a read-only projection of the approved model registry
(``ml/registry/registry.py``). A record is selectable only when its lifecycle
status is ``validated`` or ``deployed``; every other status - including
``downloaded`` and ``loaded`` - is treated as unavailable. Nothing here scans
the filesystem for checkpoints or picks the newest ``.pt`` file.

Backends are attached explicitly by the process that owns them (the API attach
point is ``services.api.main._model_service``). A backend is never constructed
implicitly from random weights or from a checkpoint that is not represented in
the registry.

Errors are typed so the HTTP layer can map them without inspecting strings:

- ``UnknownModelError``          -> 404 (unknown or unverified model)
- ``BackendNotLoadedError``      -> 503 (approved model, no loaded backend)
- ``ContextLengthExceededError`` -> 422 (prompt + output exceed context)
- ``InvalidGenerationRequestError`` -> 422 (request cannot be served as asked)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from ml.registry.registry import ModelRecord, ModelRegistry

# Only these registry lifecycle states may be served. "loaded" merely means
# weights exist on disk; it does not mean rights, compatibility or quality were
# validated.
SELECTABLE_STATUSES: frozenset[str] = frozenset({"validated", "deployed"})

DEFAULT_MAX_TOKENS = 256
MAX_OUTPUT_TOKENS = 2048
MAX_STOP_SEQUENCES = 4
MAX_STOP_LENGTH = 64


class ModelServiceError(RuntimeError):
    """Base class for model catalog/backend errors."""


class UnknownModelError(ModelServiceError):
    """The model is missing from the registry or is not selectable."""


class BackendNotLoadedError(ModelServiceError):
    """The model is selectable but no loaded backend can serve it."""


class ContextLengthExceededError(ModelServiceError):
    """The prompt plus the requested output does not fit the context window."""


class InvalidGenerationRequestError(ModelServiceError):
    """The request cannot be served as asked."""


# ---------------------------------------------------------------------------
# Metadata and generation value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelMetadata:
    """Serving identity of one model, derived from its registry record."""

    model_id: str
    display_name: str
    source: str
    revision: str
    context_length: int
    parameter_count: int
    artifact_manifest: Mapping[str, str] = field(default_factory=dict)
    license: str = ""
    is_local: bool = True
    architecture: str = ""

    def artifact_manifest_sha256(self) -> Optional[str]:
        """Canonical digest of the manifest, or ``None`` when it is empty.

        Digests are hashed as sorted ``name: sha256`` pairs so the value is
        stable across platforms and dict insertion order.
        """
        return manifest_sha256(self.artifact_manifest)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    finish_reason: str  # "stop" (EOS / stop sequence / natural end) or "length"
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class GenerationChunk:
    """One streamed piece of generated text."""

    text: str
    finish_reason: Optional[str] = None
    token_count: int = 1


@dataclass(frozen=True)
class BackendHealth:
    status: str  # "ok" | "not_loaded" | "error"
    model_id: str
    loaded: bool
    ready: bool
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "model_id": self.model_id,
            "loaded": self.loaded,
            "ready": self.ready,
            "detail": self.detail,
        }


@runtime_checkable
class ModelBackend(Protocol):
    """Typed inference backend contract.

    Implementations own weights and a tokenizer; the catalog service owns
    registry resolution and never hands a request to a backend that is not
    loaded and ready.
    """

    @property
    def metadata(self) -> ModelMetadata: ...

    @property
    def loaded(self) -> bool: ...

    def load(self) -> ModelMetadata: ...

    def unload(self) -> None: ...

    def health(self) -> BackendHealth: ...

    def ready(self) -> bool: ...

    def count_tokens(self, text: str) -> int: ...

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> GenerationResult: ...

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> Iterator[GenerationChunk]: ...


# ---------------------------------------------------------------------------
# Registry projection
# ---------------------------------------------------------------------------


def manifest_sha256(manifest: Mapping[str, str]) -> Optional[str]:
    """Hash a non-empty artifact manifest; return ``None`` for an empty one."""
    if not manifest:
        return None
    if any(
        not isinstance(name, str)
        or not name
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
        for name, digest in manifest.items()
    ):
        raise ValueError("invalid artifact manifest")
    encoded = json.dumps(dict(manifest), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def artifact_manifest_from_record(record: ModelRecord) -> Dict[str, str]:
    """Registered artifact hashes for one model (only hashes that exist)."""
    manifest: Dict[str, str] = {}
    if record.sha256:
        manifest["weights"] = record.sha256
    if record.tokenizer_sha256:
        manifest["tokenizer"] = record.tokenizer_sha256
    return manifest


def metadata_from_record(
    record: ModelRecord,
    *,
    is_local: Optional[bool] = None,
) -> ModelMetadata:
    """Build serving metadata from a registry record without inventing values."""
    return ModelMetadata(
        model_id=record.model_id,
        display_name=record.name or record.model_id,
        source=record.local_path or record.url or record.publisher or record.origin,
        revision=record.revision,
        context_length=record.context_length,
        parameter_count=record.parameter_count,
        artifact_manifest=artifact_manifest_from_record(record),
        license=record.license,
        is_local=bool(record.local_path) if is_local is None else is_local,
        architecture=record.architecture,
    )


@dataclass(frozen=True)
class ModelEntry:
    """A selectable registry record joined with live backend state."""

    metadata: ModelMetadata
    status: str
    origin: str
    publisher: str
    capabilities: Tuple[str, ...]
    license_url: str
    created_at: float
    updated_at: float
    known_limitations: Tuple[str, ...]
    backend_loaded: bool
    backend_ready: bool

    @property
    def model_id(self) -> str:
        return self.metadata.model_id

    @property
    def selectable(self) -> bool:
        return self.status in SELECTABLE_STATUSES

    def backend_dict(self) -> Dict[str, bool]:
        return {"loaded": self.backend_loaded, "ready": self.backend_ready}

    def to_openai_dict(self) -> Dict[str, Any]:
        """Compact OpenAI-style model object used by ``GET /v1/models``."""
        return {
            "id": self.model_id,
            "object": "model",
            "created": int(self.created_at),
            "owned_by": self.publisher or self.origin or "veyra",
            "capability_status": self.status,
            "context_length": self.metadata.context_length,
            "parameter_count": self.metadata.parameter_count,
            "revision": self.metadata.revision,
            "license": self.metadata.license,
            "is_local": self.metadata.is_local,
            "backend": self.backend_dict(),
        }

    def to_provenance_dict(self) -> Dict[str, Any]:
        """Full release metadata and provenance used by ``GET /v1/models/{id}``."""
        return {
            "id": self.model_id,
            "object": "model",
            "display_name": self.metadata.display_name,
            "source": self.metadata.source,
            "revision": self.metadata.revision,
            "license": self.metadata.license,
            "license_url": self.license_url,
            "is_local": self.metadata.is_local,
            "architecture": self.metadata.architecture,
            "context_length": self.metadata.context_length,
            "parameter_count": self.metadata.parameter_count,
            "artifact_manifest": dict(self.metadata.artifact_manifest),
            "artifact_manifest_sha256": self.metadata.artifact_manifest_sha256(),
            "registry": {
                "status": self.status,
                "origin": self.origin,
                "publisher": self.publisher,
                "capabilities": list(self.capabilities),
                "known_limitations": list(self.known_limitations),
                "created_at": self.created_at,
                "updated_at": self.updated_at,
            },
            "backend": self.backend_dict(),
        }


# ---------------------------------------------------------------------------
# Catalog service
# ---------------------------------------------------------------------------


class ModelService:
    """Resolve model IDs through the approved registry and manage backends.

    The registry is the only source of model identity: a backend attached to a
    model that is not selectable stays invisible to the catalog, is never
    returned by ``backend_for`` and never makes the API ready.
    """

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self._registry = registry if registry is not None else ModelRegistry()
        self._backends: Dict[str, ModelBackend] = {}

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    # -- catalog ---------------------------------------------------------

    def selectable_records(self) -> List[ModelRecord]:
        return [
            record
            for record in self._registry.list_models()
            if record.status in SELECTABLE_STATUSES
        ]

    def resolve(self, model_id: str) -> ModelRecord:
        """Return the registry record, or raise ``UnknownModelError``.

        A record that exists but is not validated/deployed is reported exactly
        like a missing one: unverified models are never exposed as available.
        """
        record = self._registry.get(model_id)
        if record is None or record.status not in SELECTABLE_STATUSES:
            raise UnknownModelError(f"Model {model_id!r} is not in the approved catalog")
        return record

    def entries(self) -> List[ModelEntry]:
        return [self._entry(record) for record in self.selectable_records()]

    def entry(self, model_id: str) -> ModelEntry:
        return self._entry(self.resolve(model_id))

    def _entry(self, record: ModelRecord) -> ModelEntry:
        backend = self._backends.get(record.model_id)
        return ModelEntry(
            metadata=metadata_from_record(record),
            status=record.status,
            origin=record.origin,
            publisher=record.publisher,
            capabilities=tuple(record.capabilities),
            license_url=record.license_url,
            created_at=record.created_at,
            updated_at=record.updated_at,
            known_limitations=tuple(record.known_limitations),
            backend_loaded=bool(backend is not None and backend.loaded),
            backend_ready=bool(backend is not None and backend.ready()),
        )

    def default_model_id(self) -> Optional[str]:
        """Deployed models win, then the lowest model ID; ``None`` if empty."""
        entries = self.entries()
        if not entries:
            return None
        return min(entries, key=lambda entry: (entry.status != "deployed", entry.model_id)).model_id

    # -- backends --------------------------------------------------------

    def attach_backend(self, backend: ModelBackend) -> None:
        """Register a backend for its model ID.

        The model must exist in the registry, but it does not have to be
        selectable: attachment is bookkeeping, serving is gated by
        ``resolve``. This makes it possible to prove that an unverified model
        with a loaded backend is still never served.
        """
        model_id = backend.metadata.model_id
        if self._registry.get(model_id) is None:
            raise UnknownModelError(f"Backend model {model_id!r} is not registered")
        self._backends[model_id] = backend

    def detach_backend(self, model_id: str) -> Optional[ModelBackend]:
        return self._backends.pop(model_id, None)

    def backend(self, model_id: str) -> Optional[ModelBackend]:
        """Attached backend, if any (regardless of registry status)."""
        return self._backends.get(model_id)

    def backend_for(self, model_id: str) -> ModelBackend:
        """Return a loaded, ready backend or raise a typed error."""
        record = self.resolve(model_id)
        backend = self._backends.get(record.model_id)
        if backend is None:
            raise BackendNotLoadedError(
                f"Model {model_id!r} is approved but no inference backend is attached"
            )
        if not backend.loaded or not backend.ready():
            raise BackendNotLoadedError(
                f"Model {model_id!r} is approved but its inference backend is not loaded"
            )
        return backend

    def load(self, model_id: str) -> ModelMetadata:
        record = self.resolve(model_id)
        backend = self._backends.get(record.model_id)
        if backend is None:
            raise BackendNotLoadedError(f"No inference backend is attached for {model_id!r}")
        return backend.load()

    def unload(self, model_id: str) -> None:
        backend = self._backends.get(model_id)
        if backend is not None:
            backend.unload()

    # -- generation ------------------------------------------------------

    def prepare_generation(
        self,
        model_id: str,
        prompt: str,
        max_tokens: Optional[int],
    ) -> Tuple[ModelBackend, int, int]:
        """Resolve + validate a generation request before any tokens are made.

        Returns ``(backend, prompt_tokens, max_tokens)``. Context capacity comes
        from the backend metadata (derived from the registry record when the
        backend was created), never from a filename or an on-disk scan.
        """
        backend = self.backend_for(model_id)
        limit = backend.metadata.context_length
        if limit <= 0:
            raise InvalidGenerationRequestError(
                f"Model {model_id!r} does not declare a usable context length"
            )
        prompt_tokens = backend.count_tokens(prompt)
        if prompt_tokens < 1:
            raise InvalidGenerationRequestError("Prompt produced no input tokens")
        if max_tokens is None:
            max_tokens = min(DEFAULT_MAX_TOKENS, max(1, limit - prompt_tokens))
        if max_tokens < 1 or max_tokens > MAX_OUTPUT_TOKENS:
            raise InvalidGenerationRequestError(
                f"max_tokens must be between 1 and {MAX_OUTPUT_TOKENS}"
            )
        if prompt_tokens + max_tokens > limit:
            raise ContextLengthExceededError(
                f"Request exceeds the model context length: "
                f"{prompt_tokens} input + {max_tokens} output tokens > {limit}"
            )
        return backend, prompt_tokens, max_tokens

    # -- health ----------------------------------------------------------

    def backend_health(self) -> List[BackendHealth]:
        """Health of attached backends whose models are selectable."""
        reports: List[BackendHealth] = []
        for model_id in sorted(self._backends):
            record = self._registry.get(model_id)
            if record is None or record.status not in SELECTABLE_STATUSES:
                continue
            reports.append(self._backends[model_id].health())
        return reports

    def ready(self) -> bool:
        return any(report.ready for report in self.backend_health())

    def health(self) -> Dict[str, Any]:
        reports = self.backend_health()
        return {
            "status": "ready" if any(report.ready for report in reports) else "not_ready",
            "catalog_size": len(self.selectable_records()),
            "default_model_id": self.default_model_id(),
            "backends": [report.to_dict() for report in reports],
        }


# ---------------------------------------------------------------------------
# Deterministic in-memory test backend
# ---------------------------------------------------------------------------

DEFAULT_TEST_TOKENS: Tuple[str, ...] = ("deterministic", " response")


class DeterministicTestBackend:
    """In-memory backend with fixed output; loads no weights and uses no RNG.

    ``count_tokens`` is a whitespace word count, so context-overflow tests can
    reason about exact numbers. Tests may override ``context_length`` with
    ``dataclasses.replace(metadata, context_length=...)``.
    """

    def __init__(
        self,
        metadata: ModelMetadata,
        tokens: Sequence[str] = DEFAULT_TEST_TOKENS,
    ) -> None:
        if not tokens:
            raise ValueError("tokens must not be empty")
        self._metadata = metadata
        self._tokens = tuple(tokens)
        self._loaded = False

    @classmethod
    def for_record(
        cls,
        record: ModelRecord,
        tokens: Sequence[str] = DEFAULT_TEST_TOKENS,
        *,
        is_local: bool = True,
    ) -> "DeterministicTestBackend":
        return cls(metadata_from_record(record, is_local=is_local), tokens)

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    def load(self) -> ModelMetadata:
        self._loaded = True
        return self._metadata

    def unload(self) -> None:
        self._loaded = False

    def ready(self) -> bool:
        return self._loaded

    def health(self) -> BackendHealth:
        return BackendHealth(
            status="ok" if self._loaded else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=self._loaded,
            ready=self._loaded,
            detail="deterministic in-memory test backend",
        )

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _require_loaded(self) -> None:
        if not self._loaded:
            raise BackendNotLoadedError(
                f"Backend for {self._metadata.model_id!r} is not loaded"
            )

    def _plan(self, max_tokens: int, stop: Sequence[str]) -> Tuple[List[str], str]:
        if max_tokens < 1:
            raise InvalidGenerationRequestError("max_tokens must be at least 1")
        tokens = list(self._tokens[:max_tokens])
        finish_reason = "length" if max_tokens < len(self._tokens) else "stop"
        if stop:
            kept: List[str] = []
            text = ""
            for token in tokens:
                candidate = text + token
                if any(marker and marker in candidate for marker in stop):
                    finish_reason = "stop"
                    break
                kept.append(token)
                text = candidate
            tokens = kept
        return tokens, finish_reason

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> GenerationResult:
        self._require_loaded()
        tokens, finish_reason = self._plan(max_tokens, stop)
        return GenerationResult(
            text="".join(tokens),
            finish_reason=finish_reason,
            prompt_tokens=self.count_tokens(prompt),
            completion_tokens=len(tokens),
        )

    def generate_stream(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: Optional[int] = None,
        stop: Sequence[str] = (),
    ) -> Iterator[GenerationChunk]:
        self._require_loaded()
        tokens, finish_reason = self._plan(max_tokens, stop)
        for token in tokens:
            yield GenerationChunk(text=token)
        yield GenerationChunk(text="", finish_reason=finish_reason, token_count=0)


__all__ = [
    "BackendHealth",
    "BackendNotLoadedError",
    "ContextLengthExceededError",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEST_TOKENS",
    "DeterministicTestBackend",
    "GenerationChunk",
    "GenerationResult",
    "InvalidGenerationRequestError",
    "MAX_OUTPUT_TOKENS",
    "MAX_STOP_LENGTH",
    "MAX_STOP_SEQUENCES",
    "ModelBackend",
    "ModelEntry",
    "ModelMetadata",
    "ModelService",
    "ModelServiceError",
    "SELECTABLE_STATUSES",
    "UnknownModelError",
    "artifact_manifest_from_record",
    "manifest_sha256",
    "metadata_from_record",
]
