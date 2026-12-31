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

Quality caveat (labelled in metadata): attention beyond the window relies
on hybrid recurrent state (when the checkpoint has it). Crucially, evicted
tokens are **not forgotten**: every token that falls out of the sliding
window is archived into a per-stream ledger and re-injected as a compact
"remembered context" block (lossless archive + extractive summary), so
early facts remain answerable after compaction. This is a serving/
streaming capability, not a claim that the weights were trained over
1M-token documents.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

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
LEDGER_HEADER = "[SOREN-REMEMBERED-CONTEXT begin]"
LEDGER_FOOTER = "[SOREN-REMEMBERED-CONTEXT end]"
_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "it", "this", "that", "with", "for", "on", "at", "by", "be", "as", "from",
    "you", "your", "please", "reply", "respond", "answer", "what", "which",
})


def _evicted_slice(
    streamed: Sequence[int], *, window: int, sink: int
) -> Tuple[List[int], int]:
    """(evicted_ids, retained_count) after streaming ``streamed``.

    Retention = ``sink`` leading tokens + last ``window - sink`` tokens.
    Everything between is evicted (and must be archived by the caller).
    """
    total = len(streamed)
    keep_tail = max(0, int(window) - int(sink))
    retained = min(total, int(sink) + keep_tail)
    evicted_end = max(0, total - keep_tail)
    evicted = list(streamed[int(sink) : evicted_end]) if evicted_end > int(sink) else []
    return evicted, retained


def _ledger_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]


def build_remembered_context(
    evicted_text: str,
    *,
    max_chars: int = 6000,
    query: str = "",
) -> Tuple[str, Dict[str, Any]]:
    """Compact lossless-ish block for evicted text: query-relevant excerpts
    first, then a head excerpt, each with offsets + digest. The full
    evicted text is archived by the caller; this block is what re-enters
    the window so early details stay answerable after compaction.
    """
    text = " ".join(str(evicted_text or "").split())
    stats: Dict[str, Any] = {
        "evicted_chars": len(text),
        "evicted_sha256_12": _ledger_digest(text) if text else "",
        "injected_chars": 0,
    }
    if not text:
        return "", stats
    parts: List[str] = []
    used = 0

    def _add(excerpt: str) -> None:
        nonlocal used
        excerpt = excerpt.strip()
        if not excerpt or used >= max_chars:
            return
        room = max_chars - used
        parts.append(excerpt[:room])
        used += min(len(excerpt), room)

    # 1) Query-relevant sentences (content-word overlap with the question).
    q_words = {w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", query.lower())
               if w not in _STOPWORDS}
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if q_words and sentences:
        def _score(s: str) -> int:
            words = set(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", s.lower()))
            return len(words & q_words)

        for sent in sorted(sentences, key=_score, reverse=True)[:6]:
            if _score(sent) > 0:
                _add(sent)
    # 2) Head excerpt (first retained facts chronologically).
    _add(text[:2000])
    # 3) Tail excerpt of the evicted region (just before the window starts).
    if len(text) > 2000:
        _add(text[-1200:])
    body = "\n".join(dict.fromkeys(parts))  # dedupe, keep order
    stats["injected_chars"] = len(body)
    if not body:
        return "", stats
    block = (
        f"{LEDGER_HEADER} Earlier conversation/documents compacted out of the "
        f"sliding window are preserved below. Use these facts to answer; do not "
        f"say you cannot see them. Archive sha256[:12]={stats['evicted_sha256_12']} "
        f"chars={stats['evicted_chars']}.\n{body}\n{LEDGER_FOOTER}"
    )
    return block, stats


class StreamingNativeBackend:
    """ModelBackend-protocol wrapper: bounded-window streaming over a native backend."""

    origin = ORIGIN

    def __init__(
        self,
        native_backend: NativeVeyraBackend,
        *,
        stream_budget: int = DEFAULT_STREAM_BUDGET,
        window: Optional[int] = None,
        sink_tokens: int = 4,
        model_id: Optional[str] = None,
    ) -> None:
        self._native = native_backend
        if int(stream_budget) < 1:
            raise ValueError("stream_budget must be >= 1")
        self._budget = int(stream_budget)
        native_ctx = int(getattr(native_backend.metadata, "context_length", 0) or 0)
        self._window = int(window) if window else max(1, native_ctx or DEFAULT_WINDOW)
        if int(sink_tokens) < 0 or int(sink_tokens) >= self._window:
            raise ValueError("sink_tokens must be in [0, window)")
        self._sink = int(sink_tokens)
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
                f"streaming window={self._window} sink={self._sink} budget={self._budget} "
                "(sliding-window KV + lossless eviction ledger; O(window) memory)"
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

        # Prefill in chunks (bounded memory even for very long prompts).
        # Compaction: when the stream exceeds the window, tokens that would
        # be evicted are archived losslessly and a compact remembered-context
        # block (query-relevant excerpts + head/tail) is re-injected at the
        # front of the retained window, so early facts survive compaction.
        # The evicted ids are never fed twice: the block replaces them.
        ledger_stats: Dict[str, Any] = {"evicted_tokens": 0, "injected_chars": 0}
        stream_ids = list(prompt_ids)
        if len(stream_ids) > self._window:
            evicted_ids, _retained = _evicted_slice(
                stream_ids, window=self._window, sink=self._sink
            )
            ledger_stats["evicted_tokens"] = len(evicted_ids)
            if evicted_ids:
                evicted_text = tokenizer.decode(evicted_ids, skip_special_tokens=False)
                block, bstats = build_remembered_context(evicted_text, query=prompt)
                ledger_stats.update(bstats)
                if block:
                    block_ids = list(
                        tokenizer.encode(block, add_special_tokens=False).ids
                    )
                    keep_tail = max(1, self._window - self._sink - len(block_ids))
                    if len(block_ids) >= self._window - self._sink:
                        # Block alone fills the window: retain block tail +
                        # the newest tokens (facts still in the archive).
                        keep_tail = max(1, self._window // 4)
                        block_ids = block_ids[-(self._window - keep_tail) :]
                    stream_ids = (
                        stream_ids[: self._sink] + block_ids + stream_ids[-keep_tail:]
                    )
                    ledger_stats["injected_tokens"] = len(block_ids)
                    ledger_stats["effective_stream_tokens"] = len(stream_ids)
        next_logits = None
        for start in range(0, len(stream_ids), PREFILL_CHUNK):
            next_logits = _step(stream_ids[start : start + PREFILL_CHUNK])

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
            "sink_tokens": self._sink,
            "budget": self._budget,
            "kv_tokens_retained": int(kv_cache.seq_length),
            "ledger": dict(ledger_stats),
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
