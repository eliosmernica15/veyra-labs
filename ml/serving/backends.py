#!/usr/bin/env python3
"""Canonical serving backend contract shared by the API and the ml layer.

This module is deliberately framework-free: it never imports FastAPI,
Starlette or anything under ``services/``. ``services.api.model_service``
re-exports these names so the HTTP layer keeps its public surface unchanged
while every inference backend implements one protocol.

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
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterator,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)

if TYPE_CHECKING:  # the metadata projection only reads registry record fields
    from ml.registry.registry import ModelRecord

# Only these registry lifecycle states may be served. "loaded" merely means
# weights exist on disk; it does not mean rights, compatibility or quality were
# validated.
SELECTABLE_STATUSES: frozenset[str] = frozenset({"validated", "deployed"})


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


def manifest_sha256(manifest: Mapping[str, str]) -> Optional[str]:
    """Hash a non-empty artifact manifest; return ``None`` for an empty one.

    Digests are hashed as sorted ``name: sha256`` pairs so the value is stable
    across platforms and dict insertion order.
    """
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
        """Canonical digest of the manifest, or ``None`` when it is empty."""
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


def artifact_manifest_from_record(record: "ModelRecord") -> Dict[str, str]:
    """Registered artifact hashes for one model (only hashes that exist)."""
    manifest: Dict[str, str] = {}
    if record.sha256:
        manifest["weights"] = record.sha256
    if record.tokenizer_sha256:
        manifest["tokenizer"] = record.tokenizer_sha256
    return manifest


def metadata_from_record(
    record: "ModelRecord",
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
        architecture=record.architecture or record.architecture_version,
    )


__all__ = [
    "BackendHealth",
    "BackendNotLoadedError",
    "ContextLengthExceededError",
    "GenerationChunk",
    "GenerationResult",
    "InvalidGenerationRequestError",
    "ModelBackend",
    "ModelMetadata",
    "ModelServiceError",
    "SELECTABLE_STATUSES",
    "UnknownModelError",
    "artifact_manifest_from_record",
    "manifest_sha256",
    "metadata_from_record",
]
