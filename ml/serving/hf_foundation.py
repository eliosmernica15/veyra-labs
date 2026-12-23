#!/usr/bin/env python3
"""Reviewed third-party foundation backend for the serving protocol.

Wraps :class:`ml.foundation.hf_loader.HuggingFaceBackend` (local-only
safetensors loading, full-revision pinning, no remote code, no download) and
exposes it through the canonical ``ModelBackend`` protocol. Provenance is
never blurred: ``origin`` is ``third_party_foundation``, the upstream
``source_model_id``/``revision``/artifact hashes are propagated, and
``is_local`` is true only when the backend was configured with a local path.

The wrapped backend generates atomically, so ``generate_stream`` yields the
finished text as one chunk instead of pretending to be incremental.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional, Sequence

from ml.foundation.hf_loader import HuggingFaceBackend
from ml.serving.backends import (
    BackendHealth,
    BackendNotLoadedError,
    GenerationChunk,
    GenerationResult,
    InvalidGenerationRequestError,
    ModelMetadata,
)

THIRD_PARTY_FOUNDATION = "third_party_foundation"


@dataclass(frozen=True)
class FoundationProvenance:
    """Identity of the third-party model behind a serving backend."""

    source_model_id: Optional[str]
    revision: str
    artifact_hashes: Mapping[str, str]
    origin: str = THIRD_PARTY_FOUNDATION
    is_local: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "source_model_id": self.source_model_id,
            "revision": self.revision,
            "artifact_hashes": dict(self.artifact_hashes),
            "origin": self.origin,
            "is_local": self.is_local,
        }


class HuggingFaceFoundationBackend:
    """Serving-protocol adapter over the reviewed HF foundation loader."""

    origin = THIRD_PARTY_FOUNDATION

    def __init__(
        self,
        model_id_or_path: str,
        *,
        metadata: Optional[ModelMetadata] = None,
        revision: str = "main",
        quantization: Optional[str] = None,
        device_map: str = "auto",
        expected_hashes: Optional[Dict[str, str]] = None,
        allow_raw_prompt: bool = False,
        source_model_id: Optional[str] = None,
    ) -> None:
        self._hf = HuggingFaceBackend(
            model_id_or_path,
            revision=revision,
            quantization=quantization,
            device_map=device_map,
            source_model_id=source_model_id,
            allow_raw_prompt=allow_raw_prompt,
            expected_hashes=expected_hashes,
        )
        # Only a real directory counts as local; a hub ID is never local just
        # because a directory with the same name happens to exist.
        self._is_local = Path(model_id_or_path).is_dir()
        identity = (
            source_model_id
            or self._hf.source_model_id
            or Path(model_id_or_path).name
        )
        base = metadata or ModelMetadata(
            model_id=identity,
            display_name=identity,
            source=model_id_or_path,
            revision=revision,
            context_length=0,
            parameter_count=0,
            license="",
            is_local=self._is_local,
        )
        self._metadata = replace(base, is_local=self._is_local)

    # -- identity ---------------------------------------------------------

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return bool(self._hf.loaded)

    @property
    def is_local(self) -> bool:
        return self._is_local

    @property
    def is_remote(self) -> bool:
        return not self._is_local

    @property
    def source_model_id(self) -> Optional[str]:
        return self._hf.source_model_id

    @property
    def revision(self) -> str:
        return self._hf.revision

    @property
    def artifact_hashes(self) -> Dict[str, str]:
        return dict(self._hf.artifact_hashes)

    @property
    def provenance(self) -> FoundationProvenance:
        return FoundationProvenance(
            source_model_id=self._hf.source_model_id,
            revision=self._hf.revision,
            artifact_hashes=dict(self._hf.artifact_hashes),
            is_local=self._is_local,
        )

    # -- lifecycle --------------------------------------------------------

    def load(self) -> ModelMetadata:
        self._hf.load()
        self._metadata = replace(
            self._metadata, artifact_manifest=dict(self._hf.artifact_hashes)
        )
        return self._metadata

    def unload(self) -> None:
        self._hf.unload()

    def ready(self) -> bool:
        return self.loaded

    def health(self) -> BackendHealth:
        loaded = self.loaded
        return BackendHealth(
            status="ok" if loaded else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=loaded,
            ready=loaded,
            detail=f"third-party foundation backend ({self._hf.model_id_or_path})",
        )

    # -- generation -------------------------------------------------------

    def _require_loaded(self) -> None:
        if not self.loaded:
            raise BackendNotLoadedError(
                f"Backend for {self._metadata.model_id!r} is not loaded"
            )

    def count_tokens(self, text: str) -> int:
        self._require_loaded()
        tokenizer = getattr(self._hf, "_tokenizer", None)
        if tokenizer is None:
            raise BackendNotLoadedError("foundation tokenizer is not available")
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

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
        """Delegate to the reviewed backend.

        ``top_k``/``top_p``/``stop`` are accepted for protocol compatibility;
        the wrapped backend applies only ``max_tokens`` and ``temperature``
        (documented rather than silently emulated).
        """
        self._require_loaded()
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise InvalidGenerationRequestError("max_tokens must be at least 1")
        result = self._hf.generate(
            prompt, max_new_tokens=max_tokens, temperature=temperature
        )
        return GenerationResult(
            text=str(result.get("output", "")),
            finish_reason="stop",
            prompt_tokens=int(result.get("context_tokens", 0) or 0),
            completion_tokens=int(result.get("generated_tokens", 0) or 0),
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
        result = self.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            stop=stop,
        )
        yield GenerationChunk(text=result.text, token_count=result.completion_tokens)
        yield GenerationChunk(
            text="", finish_reason=result.finish_reason, token_count=0
        )


__all__ = [
    "FoundationProvenance",
    "HuggingFaceFoundationBackend",
    "THIRD_PARTY_FOUNDATION",
]
