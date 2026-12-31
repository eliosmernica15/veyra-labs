#!/usr/bin/env python3
"""Streaming long-context native backend (WP65): 1M-token streams, O(window) memory.

The native Veyra checkpoints declare a small trained context (512). This
backend does not pretend the weights were trained at 1M positions. Instead
it streams arbitrarily long inputs through the checkpoint with:

* a bounded sliding-window KV cache (recent ``window`` tokens retained),
* explicit per-token ``position_ids`` rebased to the retained window, so
  RoPE angles always stay inside the trained range (no position ever
  exceeds the window), and
* prefill in chunks, so prompt processing is also O(window) at a time.

Advertised ``context_length`` is the stream budget (default 1,048,576 =
1M tokens): requests are accepted up to that many *streamed* tokens, while
attention at any step sees at most ``window`` recent tokens (plus whatever
the recurrent hybrid layers carry, when present). Memory is therefore
bounded regardless of stream length — the free-CPU way to a 1M context
without 1M-token training or quadratic attention.

Quality caveat (labelled in metadata): recall beyond the window relies on
hybrid recurrent state (when the checkpoint has it) or is simply not
attended to. This is a serving/streaming capability, not a claim that the
weights were trained over 1M-token documents.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence

import torch

from ml.serving.backends import (
    BackendHealth,
    GenerationChunk,
    GenerationResult,
    InvalidGenerationRequestError,
    ModelMetadata,
)
from ml.serving.native_veyra import NativeVeyraBackend, _sample_token

ORIGIN = "native_soren_streaming"
DEFAULT_STREAM_BUDGET = 1_048_576  # 1M tokens
DEFAULT_WINDOW = 512
PREFILL_CHUNK = 128


class StreamingNativeBackend:
    """ModelBackend-protocol wrapper: bounded-window streaming over a native backend."""

    origin = ORIGIN

    def __init__(
        self,
        native_backend: NativeVeyraBackend,
        *,
        stream_budget: int = DEFAULT_STREAM_BUDGET,
        window: Optional[int] = None,
        model_id: Optional[str] = None,
    ) -> None:
        self._native = native_backend
        if int(stream_budget) < 1:
            raise ValueError("stream_budget must be >= 1")
        self._budget = int(stream_budget)
        native_ctx = int(getattr(native_backend.metadata, "context_length", 0) or 0)
        self._window = int(window) if window else max(1, native_ctx or DEFAULT_WINDOW)
        base = native_backend.metadata
        self._metadata = replace(
            base,
            model_id=model_id or f"{base.model_id}-stream1m",
            display_name=f"{base.display_name} (Streaming 1M)",
            source=f"streaming-window{self._window} over {base.source}",
            context_length=self._budget,
        )
        self._last_stream: Dict[str, Any] = {}

    # -- identity / lifecycle ----------------------------------------------

    @property
    def metadata(self) -> ModelMetadata:
        return self._metadata

    @property
    def loaded(self) -> bool:
        return bool(getattr(self._native, "loaded", False))

    @property
    def is_local(self) -> bool:
        return True

    @property
    def is_remote(self) -> bool:
        return False

    @property
    def native_backend(self) -> NativeVeyraBackend:
        return self._native

    @property
    def last_stream(self) -> Dict[str, Any]:
        return dict(self._last_stream)

    @property
    def window(self) -> int:
        return self._window

    def load(self) -> ModelMetadata:
        self._native.load()
        return self._metadata

    def unload(self) -> None:
        self._native.unload()

    def ready(self) -> bool:
        return bool(getattr(self._native, "ready", lambda: False)())

    def health(self) -> BackendHealth:
        return BackendHealth(
            status="ok" if self.ready() else "not_loaded",
            model_id=self._metadata.model_id,
            loaded=self.loaded,
            ready=self.ready(),
            detail=(
                f"streaming window={self._window} budget={self._budget} "
                "(sliding-window KV, rebased positions; O(window) memory)"
            ),
        )

    def count_tokens(self, text: str) -> int:
        return int(self._native.count_tokens(text))

    # -- generation ----------------------------------------------------------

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
        if not self.loaded:
            from ml.serving.backends import BackendNotLoadedError

            raise BackendNotLoadedError(f"Backend for {self._metadata.model_id!r} is not loaded")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise InvalidGenerationRequestError("max_tokens must be at least 1")
        model = self._native._model  # noqa: SLF001 - same serving package wrapper
        tokenizer = self._native._tokenizer  # noqa: SLF001
        config = self._native._config  # noqa: SLF001
        assert model is not None and tokenizer is not None and config is not None
        prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
        if not prompt_ids:
            raise InvalidGenerationRequestError("Prompt produced no input tokens")
        if len(prompt_ids) + max_tokens > self._budget:
            raise InvalidGenerationRequestError(
                f"stream exceeds budget: {len(prompt_ids)} input + {max_tokens} output "
                f"> {self._budget} tokens"
            )
        device = next(model.parameters()).device
        from ml.models.veyra005 import VeyraKVCache

        kv_cache = VeyraKVCache(config.num_layers, window=self._window)
        hybrid = bool(getattr(config, "hybrid_linear_attention", False))
        recurrent_states: Optional[Dict[int, torch.Tensor]] = {} if hybrid else None
        eos_id = tokenizer.token_to_id("</s>")
        eot_id = tokenizer.token_to_id("<|eot|>")
        stop_ids = {tid for tid in (eos_id, eot_id) if tid is not None}
        markers = tuple(marker for marker in stop if marker)

        def _step(ids: list[int]) -> torch.Tensor:
            idx = torch.tensor([ids], dtype=torch.long, device=device)
            past = kv_cache.seq_length
            # Rebase positions to the retained window: RoPE angles stay in the
            # trained range no matter how long the stream runs.
            positions = torch.arange(past, past + len(ids), device=device).unsqueeze(0)
            positions = positions.clamp(max=self._window - 1)
            out = model(
                idx,
                position_ids=positions,
                kv_cache=kv_cache,
                recurrent_states=recurrent_states,
                use_cache=True,
                return_dict=True,
            )
            return out.logits[:, -1, :].float()

        # Prefill in chunks (bounded memory even for very long prompts);
        # keep the final chunk's logits for the first sampled token.
        next_logits = None
        for start in range(0, len(prompt_ids), PREFILL_CHUNK):
            next_logits = _step(prompt_ids[start : start + PREFILL_CHUNK])

        generated: list[int] = []
        emitted = ""
        finish_reason = "length"
        for _step_i in range(max_tokens):
            if next_logits is None:
                break
            token_id = _sample_token(next_logits, temperature, top_k, top_p)
            generated.append(token_id)
            text = tokenizer.decode(generated, skip_special_tokens=True)
            cut = min((text.find(m) for m in markers if m in text), default=-1)
            if cut >= 0:
                safe = text[:cut]
                delta = safe[len(emitted) :] if len(safe) > len(emitted) else ""
                finish_reason = "stop"
                yield GenerationChunk(text=delta, token_count=1)
                break
            delta = text[len(emitted) :]
            emitted = text
            if token_id in stop_ids:
                finish_reason = "stop"
                yield GenerationChunk(text=delta, token_count=1)
                break
            yield GenerationChunk(text=delta, token_count=1)
            next_logits = _step([token_id])

        self._last_stream = {
            "prompt_tokens_streamed": len(prompt_ids),
            "completion_tokens": len(generated),
            "window": self._window,
            "budget": self._budget,
            "kv_tokens_retained": int(kv_cache.seq_length),
        }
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
            (c.finish_reason for c in reversed(chunks) if c.finish_reason), "stop"
        )
        return GenerationResult(
            text="".join(c.text for c in chunks),
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=sum(c.token_count for c in chunks),
        )


def wrap_native_streaming(
    native_backend: Any,
    *,
    stream_budget: int = DEFAULT_STREAM_BUDGET,
    window: Optional[int] = None,
) -> Optional["StreamingNativeBackend"]:
    """Wrap a NativeVeyraBackend for long streams; None for other backends."""
    if not isinstance(native_backend, NativeVeyraBackend):
        return None
    return StreamingNativeBackend(
        native_backend, stream_budget=stream_budget, window=window
    )


__all__ = [
    "DEFAULT_STREAM_BUDGET",
    "DEFAULT_WINDOW",
    "ORIGIN",
    "StreamingNativeBackend",
    "wrap_native_streaming",
]
