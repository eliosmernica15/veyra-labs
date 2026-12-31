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

from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple  # noqa: F401

from ml.registry.registry import ModelRecord, ModelRegistry
from ml.serving.backends import (
    BackendHealth,
    BackendNotLoadedError,
    ContextLengthExceededError,
    GenerationChunk,
    GenerationResult,
    InvalidGenerationRequestError,
    ModelBackend,
    ModelMetadata,
    ModelServiceError,
    SELECTABLE_STATUSES,
    UnknownModelError,
    artifact_manifest_from_record,
    manifest_sha256,
    metadata_from_record,
)
from ml.serving.native_veyra import NativeVeyraBackend

DEFAULT_MAX_TOKENS = 256
MAX_OUTPUT_TOKENS = 8192
MAX_STOP_SEQUENCES = 4
MAX_STOP_LENGTH = 64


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
            "display_name": self.metadata.display_name,
            "status": self.status,
            "capability_status": "experimental" if self.origin == "legacy-checkpoint" else self.status,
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
        metadata = metadata_from_record(record)
        if backend is not None:
            # Prefer the context the attached backend actually serves when it
            # exceeds the registry record (e.g. connected/streaming backends
            # whose effective window is larger than the native checkpoint's
            # trained context). Never shrink below the record value.
            served = int(getattr(backend.metadata, "context_length", 0) or 0)
            if served > int(metadata.context_length or 0):
                metadata = replace(metadata, context_length=served)
        return ModelEntry(
            metadata=metadata,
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
        """The admin-selected default release, else deployed-first then lowest ID.

        ``default_release`` is written by the protected activation route
        through the registry ``AliasStore``. It only wins while it still points
        at a selectable record; otherwise the deterministic catalog order
        applies and a stale alias can never serve an unverified model.
        """
        aliased = self._registry.aliases.get("default_release")
        if aliased:
            record = self._registry.get(aliased)
            if record is not None and record.status in SELECTABLE_STATUSES:
                return aliased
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

    def register_legacy_checkpoint(
        self, *, model_id: str, metadata: ModelMetadata, backend: Any
    ) -> ModelRecord:
        """Register one explicitly selected legacy checkpoint in memory only.

        This is used only by the opt-in legacy compatibility surface. The
        record is never persisted to the registry database and can serve only
        while that compatibility mode remains enabled.
        """
        record = ModelRecord(
            model_id=model_id,
            name=metadata.display_name,
            publisher="veyra",
            revision=metadata.revision,
            architecture=metadata.architecture,
            parameter_count=metadata.parameter_count,
            context_length=metadata.context_length,
            license=metadata.license,
            status="validated",
            local_path=metadata.source,
            sha256=dict(metadata.artifact_manifest).get("weights", ""),
            tokenizer_sha256=dict(metadata.artifact_manifest).get("tokenizer", ""),
            origin="legacy-checkpoint",
            capabilities=["legacy-checkpoint"],
        )
        self._registry.records[model_id] = record
        self._backends[model_id] = backend
        return record

    def unregister_model(self, model_id: str) -> None:
        """Remove an in-memory compatibility record without touching disk."""
        self._registry.records.pop(model_id, None)
        self._backends.pop(model_id, None)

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


class LegacyCheckpointBackend:
    """Adapter over the existing legacy ``get_model()`` checkpoint lifecycle.

    The legacy path loads the newest checkpoint exactly as ``/api/generate``
    does today, including its tokenizer identity checks. This adapter exposes
    that raw model/tokenizer pair through the same backend protocol used by
    the registry-backed Soren service. It is only attached when the explicit
    legacy compatibility mode is enabled; production Soren serving remains
    registry-resolved and never uses this fallback.
    """

    def __init__(self, metadata: ModelMetadata) -> None:
        self._metadata = metadata
        self._model: Any = None
        self._config: Any = None
        self._tokenizer: Any = None
        self._loaded = False
        self._stream_calls = 0

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def stream_calls(self) -> int:
        return self._stream_calls

    def bind_loaded(self, model: Any, config: Any, tokenizer: Any) -> None:
        self._model = model
        self._config = config
        self._tokenizer = tokenizer
        object.__setattr__(self._metadata, "context_length", int(getattr(config, "context_length", 0) or 0))
        self._loaded = True

    def load(self) -> ModelMetadata:
        self._loaded = True
        return self._metadata

    def unload(self) -> None:
        self._loaded = False

    def ready(self) -> bool:
        return self._loaded and self._model is not None and self._tokenizer is not None

    def health(self) -> BackendHealth:
        return BackendHealth(
            status="ok" if self.ready() else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=self._loaded,
            ready=self.ready(),
            detail="legacy checkpoint compatibility backend",
        )

    def _require_loaded(self) -> None:
        if not self.ready():
            raise BackendNotLoadedError(
                f"Backend for {self._metadata.model_id!r} is not loaded"
            )

    def count_tokens(self, text: str) -> int:
        self._require_loaded()
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def _run_stream(self, prompt: str, *, max_tokens: int, temperature: float, top_p: float, top_k: Optional[int], stop: Sequence[str]) -> Iterator[GenerationChunk]:
        self._require_loaded()
        self._stream_calls += 1
        import torch

        input_ids = torch.tensor([self._tokenizer.encode(prompt, add_special_tokens=False).ids], dtype=torch.long)
        eos_id = self._tokenizer.token_to_id("</s>")
        pad_id = self._tokenizer.token_to_id("<pad>")
        generated_ids: List[int] = []
        emitted = ""
        finish_reason = "length"
        markers = tuple(marker for marker in stop if marker)
        prompt_len = int(input_ids.shape[1])
        for output in self._model.generate_stream(
            input_ids,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        ):
            # Modern models yield (token, sequence); legacy/fake streams may
            # yield either a full sequence or only the newly generated token(s).
            values = output[1] if isinstance(output, tuple) else output
            sequence_ids = [int(v) for v in values[0].tolist()]
            generated_ids = sequence_ids[prompt_len:] if len(sequence_ids) > prompt_len else sequence_ids
            text = self._tokenizer.decode(generated_ids)
            cut = min((text.find(marker) for marker in markers if marker in text), default=-1)
            if cut >= 0:
                safe = text[:cut]
                delta = safe[len(emitted):] if len(safe) > len(emitted) else ""
                finish_reason = "stop"
                yield GenerationChunk(text=delta, token_count=1)
                break
            delta = text[len(emitted):]
            emitted = text
            if generated_ids and generated_ids[-1] == eos_id:
                finish_reason = "stop"
                yield GenerationChunk(text=delta, token_count=1)
                break
            if cut >= 0:
                finish_reason = "stop"
                break
            yield GenerationChunk(text=delta, token_count=1)
        else:
            # Fake/legacy streams may yield a full sequence or a generated
            # continuation. Decode the final generated slice once more so a
            # stop marker split across chunks is still honored.
            if generated_ids:
                text = self._tokenizer.decode(generated_ids)
                cut = min((text.find(marker) for marker in markers if marker in text), default=-1)
                if cut >= 0 and text[:cut] != emitted:
                    safe = text[:cut]
                    delta = safe[len(emitted):] if len(safe) > len(emitted) else ""
                    finish_reason = "stop"
                    yield GenerationChunk(text=delta, token_count=1)
        yield GenerationChunk(text="", finish_reason=finish_reason, token_count=0)
        # The terminating chunk carries no generated-token count; callers that
        # need usage should count yielded deltas. Keep completion_tokens based
        # on the generated IDs decoded above by exposing them via the final
        # chunk's token_count being replaced in generate().

    def generate_stream(self, prompt: str, **kwargs: Any) -> Iterator[GenerationChunk]:
        yield from self._run_stream(
            prompt,
            max_tokens=int(kwargs.get("max_tokens", 1)),
            temperature=float(kwargs.get("temperature", 1.0)),
            top_p=float(kwargs.get("top_p", 1.0)),
            top_k=kwargs.get("top_k"),
            stop=tuple(kwargs.get("stop", ()) or ()),
        )

    def generate(self, prompt: str, **kwargs: Any) -> GenerationResult:
        prompt_tokens = self.count_tokens(prompt)
        chunks = list(self.generate_stream(prompt, **kwargs))
        return GenerationResult(
            text="".join(chunk.text for chunk in chunks),
            finish_reason=next((c.finish_reason for c in reversed(chunks) if c.finish_reason), "stop"),
            prompt_tokens=prompt_tokens,
            completion_tokens=sum(c.token_count for c in chunks),
        )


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
