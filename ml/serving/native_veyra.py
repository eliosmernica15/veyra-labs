#!/usr/bin/env python3
"""Native Soren/Veyra checkpoint backend.

Loads an exact checkpoint directory through
``ml.models.loader.load_any_checkpoint`` and serves it through the canonical
``ModelBackend`` protocol. There is no random-weight fallback: a checkpoint
that cannot be verified against its release record, tokenizer and artifact
manifest is refused at load time.

Identity rules
--------------
- weights and tokenizer hashes come from the checkpoint metadata; the
  safetensors loader re-verifies the weight digest against the file,
- when a ``ModelRecord`` is supplied, its weight/tokenizer hashes and
  artifact-manifest digest must match the checkpoint exactly,
- the tokenizer file must match both the checkpoint's recorded tokenizer hash
  and the model vocabulary size.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch

from ml.models.loader import load_any_checkpoint
from ml.registry.registry import ModelRecord
from ml.serving.backends import (
    BackendHealth,
    BackendNotLoadedError,
    ContextLengthExceededError,
    GenerationChunk,
    GenerationResult,
    InvalidGenerationRequestError,
    ModelMetadata,
    manifest_sha256,
)
from ml.tokenizer.artifacts import sha256_file
from ml.tokenizer.train_tokenizer import load_tokenizer

NATIVE_ORIGIN = "native_soren"

_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


class CheckpointMismatchError(RuntimeError):
    """The checkpoint does not match the release record or its own manifest."""


def _read_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _checkpoint_metadata_path(checkpoint: Path) -> Optional[Path]:
    if checkpoint.is_dir():
        candidate = checkpoint / "metadata.json"
        return candidate if candidate.is_file() else None
    if checkpoint.suffix == ".safetensors":
        candidate = checkpoint.with_suffix(".meta.json")
        if candidate.is_file():
            return candidate
        candidate = checkpoint.parent / "metadata.json"
        return candidate if candidate.is_file() else None
    return None


def _weights_path(checkpoint: Path) -> Optional[Path]:
    if checkpoint.is_dir():
        for name in ("model.safetensors", "checkpoint_final.pt"):
            candidate = checkpoint / name
            if candidate.is_file():
                return candidate
        return None
    return checkpoint if checkpoint.is_file() else None


def _valid_digest(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and _SHA256_PATTERN.fullmatch(value) else None


def _collect_manifest(checkpoint: Path, tokenizer_path: Optional[Path]) -> Dict[str, str]:
    """Artifact manifest (weights + tokenizer hashes) declared by a checkpoint.

    The weights digest is taken from the checkpoint metadata when present and
    otherwise computed from the file. The tokenizer digest is always computed
    from the file so a swapped tokenizer is refused before any weights load.
    """
    metadata = _read_json(_checkpoint_metadata_path(checkpoint))
    manifest: Dict[str, str] = {}

    weights = _valid_digest(metadata.get("weights_sha256"))
    if weights is None:
        weights_file = _weights_path(checkpoint)
        if weights_file is not None:
            weights = sha256_file(weights_file)
    if weights is not None:
        manifest["weights"] = weights

    tokenizer = _valid_digest(metadata.get("tokenizer_sha256"))
    if tokenizer_path is not None:
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
        actual = sha256_file(tokenizer_path)
        if tokenizer is not None and tokenizer.lower() != actual.lower():
            raise CheckpointMismatchError(
                "tokenizer file does not match the checkpoint's recorded tokenizer hash"
            )
        tokenizer = actual
    if tokenizer is not None:
        manifest["tokenizer"] = tokenizer
    return manifest


def _sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: Optional[int],
    top_p: float,
) -> int:
    """Sample one token from ``logits`` with the API's temperature/top-k/top-p."""
    if temperature is None or temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())
    scaled = logits / max(float(temperature), 1e-6)
    if top_k is not None and top_k > 0:
        k_eff = min(int(top_k), scaled.size(-1))
        threshold = torch.topk(scaled, k_eff, dim=-1).values[..., -1, None]
        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cumulative > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        mask = torch.zeros_like(scaled, dtype=torch.bool).scatter(1, sorted_indices, remove)
        scaled = scaled.masked_fill(mask, float("-inf"))
    probabilities = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probabilities, num_samples=1).item())


class NativeVeyraBackend:
    """Exact-checkpoint backend for native Soren/Veyra releases.

    ``load()`` is the only place weights enter memory; it verifies the
    checkpoint against the optional ``ModelRecord`` first and raises
    ``CheckpointMismatchError`` instead of serving an unverified artifact.
    """

    origin = NATIVE_ORIGIN

    def __init__(
        self,
        checkpoint: Path,
        *,
        record: Optional[ModelRecord] = None,
        tokenizer_path: Optional[Path] = None,
        release_id: Optional[str] = None,
        license: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        self._checkpoint = Path(checkpoint)
        if not self._checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {self._checkpoint}")
        self._record = record
        self._device = device
        self._checkpoint_metadata = _read_json(_checkpoint_metadata_path(self._checkpoint))

        recorded_tokenizer = self._checkpoint_metadata.get("tokenizer_path")
        tokenizer = tokenizer_path
        if tokenizer is None and isinstance(recorded_tokenizer, str) and recorded_tokenizer:
            tokenizer = Path(recorded_tokenizer)
        self._tokenizer_path = Path(tokenizer) if tokenizer is not None else None

        self._release_id = (
            (record.model_id if record is not None else None)
            or release_id
            or _string_or_none(self._checkpoint_metadata.get("release_id"))
            or _string_or_none(self._checkpoint_metadata.get("model_id"))
            or self._checkpoint.name
        )
        self._license = (
            license
            or (record.license if record is not None else "")
            or _string_or_none(self._checkpoint_metadata.get("license"))
            or ""
        )
        self._manifest = _collect_manifest(self._checkpoint, self._tokenizer_path)

        self._model: Optional[torch.nn.Module] = None
        self._config: Any = None
        self._state: Dict[str, Any] = {}
        self._tokenizer: Any = None
        self._loaded = False
        self._last_error = ""
        self._metadata = self._build_metadata()

    # -- identity ---------------------------------------------------------

    @property
    def checkpoint(self) -> Path:
        return self._checkpoint

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def is_local(self) -> bool:
        return True

    @property
    def is_remote(self) -> bool:
        return False

    @property
    def artifact_hashes(self) -> Dict[str, str]:
        return dict(self._manifest)

    def _build_metadata(self) -> ModelMetadata:
        record = self._record
        config = self._config
        architecture = ""
        context_length = 0
        parameter_count = 0
        if config is not None:
            architecture = str(getattr(config, "architecture_version", "") or "")
            context_length = int(getattr(config, "context_length", 0) or 0)
        if self._model is not None:
            parameter_count = int(sum(p.numel() for p in self._model.parameters()))
        if record is not None:
            architecture = architecture or record.architecture_version or record.architecture
            context_length = context_length or record.context_length
            parameter_count = parameter_count or record.parameter_count
        architecture = architecture or str(
            self._checkpoint_metadata.get("architecture_version") or ""
        )
        if not context_length:
            config_dict = self._checkpoint_metadata.get("config")
            if isinstance(config_dict, dict):
                context_length = int(config_dict.get("context_length", 0) or 0)
        revision = record.revision if record is not None else str(
            self._checkpoint_metadata.get("revision") or ""
        )
        return ModelMetadata(
            model_id=self._release_id,
            display_name=(record.name if record is not None and record.name else self._release_id),
            source=str(self._checkpoint),
            revision=revision,
            context_length=context_length,
            parameter_count=parameter_count,
            artifact_manifest=dict(self._manifest),
            license=self._license,
            is_local=True,
            architecture=architecture,
        )

    def _verify_record(self) -> None:
        record = self._record
        if record is None:
            return
        if record.local_path and Path(record.local_path).resolve() != self._checkpoint.resolve():
            raise CheckpointMismatchError("checkpoint path does not match the release record")
        weights = self._manifest.get("weights")
        if record.sha256 and (weights is None or weights.lower() != record.sha256.lower()):
            raise CheckpointMismatchError(
                "checkpoint weights hash does not match the release record"
            )
        tokenizer = self._manifest.get("tokenizer")
        if record.tokenizer_sha256 and (
            tokenizer is None or tokenizer.lower() != record.tokenizer_sha256.lower()
        ):
            raise CheckpointMismatchError(
                "checkpoint tokenizer hash does not match the release record"
            )
        if record.artifact_manifest_sha256:
            try:
                digest = manifest_sha256(self._manifest)
            except ValueError as exc:
                raise CheckpointMismatchError("checkpoint artifact manifest is invalid") from exc
            if digest is None or digest.lower() != record.artifact_manifest_sha256.lower():
                raise CheckpointMismatchError(
                    "checkpoint artifact manifest does not match the release record"
                )
        recorded_revision = _string_or_none(self._checkpoint_metadata.get("revision"))
        if (
            record.revision
            and record.revision.lower() not in {"unpinned", "unknown"}
            and recorded_revision
            and recorded_revision != record.revision
        ):
            raise CheckpointMismatchError("checkpoint revision does not match the release record")

    def _verify_loaded(self, model: torch.nn.Module, config: Any) -> None:
        record = self._record
        if record is None:
            return
        parameter_count = int(sum(p.numel() for p in model.parameters()))
        if record.parameter_count and record.parameter_count != parameter_count:
            raise CheckpointMismatchError(
                "checkpoint parameter count does not match the release record"
            )
        context_length = int(getattr(config, "context_length", 0) or 0)
        if record.context_length and record.context_length != context_length:
            raise CheckpointMismatchError(
                "checkpoint context length does not match the release record"
            )
        architecture = str(getattr(config, "architecture_version", "") or "")
        if (
            record.architecture_version
            and architecture
            and record.architecture_version != architecture
        ):
            raise CheckpointMismatchError(
                "checkpoint architecture does not match the release record"
            )

    # -- lifecycle --------------------------------------------------------

    @classmethod
    def from_record(
        cls,
        record: ModelRecord,
        *,
        tokenizer_path: Optional[Path] = None,
        device: str = "cpu",
    ) -> "NativeVeyraBackend":
        """Build a backend for a registry record with a local checkpoint path."""
        if not record.local_path:
            raise CheckpointMismatchError(
                f"release {record.model_id!r} has no local checkpoint path"
            )
        tokenizer = tokenizer_path
        if tokenizer is None and record.tokenizer:
            candidate = Path(record.tokenizer)
            if candidate.exists():
                tokenizer = candidate
        return cls(
            Path(record.local_path),
            record=record,
            tokenizer_path=tokenizer,
            device=device,
        )

    def load(self) -> ModelMetadata:
        if self._loaded:
            return self._metadata
        if self._tokenizer_path is None:
            raise CheckpointMismatchError(
                "a tokenizer path is required to serve this checkpoint"
            )
        if not self._tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {self._tokenizer_path}")
        try:
            self._verify_record()
        except CheckpointMismatchError as exc:
            self._last_error = str(exc)
            raise
        try:
            model, state, config = load_any_checkpoint(
                self._checkpoint,
                device=self._device,
                verify_tokenizer_path=self._tokenizer_path,
            )
        except ValueError as exc:
            self._last_error = str(exc)
            raise CheckpointMismatchError(str(exc)) from exc
        tokenizer = load_tokenizer(self._tokenizer_path)
        if tokenizer.get_vocab_size() != int(getattr(config, "vocab_size", 0)):
            self._last_error = "tokenizer vocabulary does not match the checkpoint config"
            raise CheckpointMismatchError(self._last_error)
        try:
            self._verify_loaded(model, config)
        except CheckpointMismatchError as exc:
            self._last_error = str(exc)
            raise
        weights = _valid_digest(state.get("weights_sha256"))
        if weights is not None:
            self._manifest["weights"] = weights
        self._manifest["tokenizer"] = sha256_file(self._tokenizer_path)
        self._model = model.eval()
        self._state = state
        self._config = config
        self._tokenizer = tokenizer
        self._metadata = self._build_metadata()
        self._loaded = True
        self._last_error = ""
        return self._metadata

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._loaded = False
        if torch.cuda.is_available():  # pragma: no cover - CPU test environment
            torch.cuda.empty_cache()

    def ready(self) -> bool:
        return self._loaded and self._model is not None and self._tokenizer is not None

    def health(self) -> BackendHealth:
        if self.ready():
            return BackendHealth(
                status="ok",
                model_id=self._release_id,
                loaded=True,
                ready=True,
                detail=f"native checkpoint {self._checkpoint}",
            )
        return BackendHealth(
            status="not_loaded",
            model_id=self._release_id,
            loaded=self._loaded,
            ready=False,
            detail=self._last_error or "native checkpoint is not loaded",
        )

    def _require_loaded(self) -> None:
        if not self.ready():
            raise BackendNotLoadedError(f"Backend for {self._release_id!r} is not loaded")

    # -- tokenization -----------------------------------------------------

    def _encode(self, text: str) -> List[int]:
        if not isinstance(text, str):
            raise InvalidGenerationRequestError("prompt must be text")
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def count_tokens(self, text: str) -> int:
        self._require_loaded()
        return len(self._encode(text))

    # -- generation -------------------------------------------------------

    def _context_limit(self) -> int:
        return int(self._metadata.context_length or 0)

    def _prepare(self, prompt: str, max_tokens: int) -> List[int]:
        self._require_loaded()
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise InvalidGenerationRequestError("max_tokens must be at least 1")
        prompt_ids = self._encode(prompt)
        if not prompt_ids:
            raise InvalidGenerationRequestError("Prompt produced no input tokens")
        limit = self._context_limit()
        if limit > 0 and len(prompt_ids) + max_tokens > limit:
            raise ContextLengthExceededError(
                f"Request exceeds the model context length: "
                f"{len(prompt_ids)} input + {max_tokens} output tokens > {limit}"
            )
        return prompt_ids

    @torch.no_grad()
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
        prompt_ids = self._prepare(prompt, max_tokens)
        assert self._model is not None and self._tokenizer is not None
        device = next(self._model.parameters()).device
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        hybrid = bool(getattr(self._config, "hybrid_linear_attention", False))
        recurrent_states: Optional[Dict[int, torch.Tensor]] = {} if hybrid else None
        kv_cache = None
        eos_id = self._tokenizer.token_to_id("</s>")
        eot_id = self._tokenizer.token_to_id("<|eot|>")
        stop_ids = {tid for tid in (eos_id, eot_id) if tid is not None}
        markers = tuple(marker for marker in stop if marker)
        generated: List[int] = []
        emitted = ""
        finish_reason = "length"

        for _step in range(max_tokens):
            out = self._model(
                input_ids,
                kv_cache=kv_cache,
                recurrent_states=recurrent_states,
                use_cache=True,
                return_dict=True,
            )
            kv_cache = getattr(out, "kv_cache", None)
            logits = out.logits[:, -1, :].float()
            token_id = _sample_token(logits, temperature, top_k, top_p)
            generated.append(token_id)
            input_ids = torch.tensor([[token_id]], dtype=torch.long, device=device)

            text = self._tokenizer.decode(generated, skip_special_tokens=True)
            cut = min((text.find(marker) for marker in markers if marker in text), default=-1)
            if cut >= 0:
                safe = text[:cut]
                delta = safe[len(emitted):] if len(safe) > len(emitted) else ""
                finish_reason = "stop"
                yield GenerationChunk(text=delta, token_count=1)
                break
            delta = text[len(emitted):]
            emitted = text
            if token_id in stop_ids:
                finish_reason = "stop"
                yield GenerationChunk(text=delta, token_count=1)
                break
            yield GenerationChunk(text=delta, token_count=1)

        yield GenerationChunk(text="", finish_reason=finish_reason, token_count=0)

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
        prompt_tokens = self.count_tokens(prompt)
        chunks = list(
            self.generate_stream(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop=stop,
            )
        )
        finish_reason = next(
            (chunk.finish_reason for chunk in reversed(chunks) if chunk.finish_reason),
            "stop",
        )
        return GenerationResult(
            text="".join(chunk.text for chunk in chunks),
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=sum(chunk.token_count for chunk in chunks),
        )


def _string_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


__all__ = [
    "CheckpointMismatchError",
    "NATIVE_ORIGIN",
    "NativeVeyraBackend",
]
