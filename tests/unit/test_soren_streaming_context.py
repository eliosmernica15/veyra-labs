#!/usr/bin/env python3
"""Streaming long-context (WP65) + truncation-regression tests (no network)."""
from __future__ import annotations

import pytest
import torch

from ml.models.loader import save_safetensors_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.models.veyra005 import VeyraKVCache
from ml.serving.streaming_native import DEFAULT_STREAM_BUDGET, wrap_native_streaming
from ml.tokenizer.artifacts import sha256_file
from ml.tokenizer.schema import build_versioned_bpe_tokenizer


@pytest.fixture()
def tiny_native_backend(tmp_path):
    """Real tiny NativeVeyraBackend over a saved checkpoint (seeded model)."""
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog " * 40, encoding="utf-8")
    tokenizer, _manifest = build_versioned_bpe_tokenizer([corpus], vocab_size=200, min_frequency=1)
    tok_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tok_path))
    config = Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=tokenizer.get_vocab_size(),
        context_length=64,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=0,
    )
    torch.manual_seed(7)
    model = Veyra007ForCausalLM(config)
    ckpt = tmp_path / "ckpt"
    save_safetensors_checkpoint(
        ckpt, model,
        {
            "architecture_version": config.architecture_version,
            "config": config.to_dict(),
            "vocab_size": config.vocab_size,
            "model_id": "soren-tiny-stream",
            "tokenizer_sha256": sha256_file(tok_path),
        },
    )
    from ml.serving.native_veyra import NativeVeyraBackend

    backend = NativeVeyraBackend(ckpt, tokenizer_path=tok_path)
    backend.load()
    return backend


def test_kv_cache_window_bounds_retained_tokens():
    cache = VeyraKVCache(1, window=8)
    for _ in range(5):
        k = torch.randn(1, 2, 4, 4)
        v = torch.randn(1, 2, 4, 4)
        cache.layers[0].update(k, v)
    assert cache.seq_length == 8
    unbounded = VeyraKVCache(1)
    for _ in range(5):
        unbounded.layers[0].update(torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 4))
    assert unbounded.seq_length == 20


def test_streaming_matches_native_on_short_prompt(tiny_native_backend):
    wrapped = wrap_native_streaming(tiny_native_backend, window=64)
    assert wrapped is not None
    prompt = "the quick brown fox"
    native = tiny_native_backend.generate(prompt, max_tokens=5, temperature=0.0)
    streamed = wrapped.generate(prompt, max_tokens=5, temperature=0.0)
    assert streamed.text == native.text
    assert wrapped.metadata.context_length == DEFAULT_STREAM_BUDGET
    assert wrapped.last_stream["kv_tokens_retained"] <= 64


def test_streaming_long_prompt_stays_bounded(tiny_native_backend):
    wrapped = wrap_native_streaming(tiny_native_backend, window=32)
    assert wrapped is not None
    long_prompt = "the quick brown fox jumps over the lazy dog " * 200
    result = wrapped.generate(long_prompt, max_tokens=4, temperature=0.0)
    assert result.completion_tokens >= 1
    info = wrapped.last_stream
    assert info["prompt_tokens_streamed"] > 32 * 4  # far beyond the window
    assert info["kv_tokens_retained"] <= 32


def test_eviction_ledger_preserves_early_facts():
    from ml.serving.streaming_native import (
        LEDGER_HEADER,
        _evicted_slice,
        build_remembered_context,
    )

    # Planted fact early, then many filler sentences, then the question.
    early = "The secret launch code is ZEBRA-42. The vault opens at dawn."
    filler = " ".join(f"Padding sentence number {i} discusses weather." for i in range(300))
    question = "What is the secret launch code? Reply with the code only."
    full = f"{early} {filler} {question}"
    ids = list(range(20000))  # token ids are indices for slice logic only
    evicted, retained = _evicted_slice(ids, window=512, sink=4)
    assert retained == 512
    assert evicted[0] == 4 and len(evicted) == 20000 - 512
    block, stats = build_remembered_context(full, query=question)
    assert LEDGER_HEADER in block
    assert "ZEBRA-42" in block  # early fact survives compaction
    assert stats["evicted_chars"] > 6000
    assert 0 < stats["injected_chars"] <= 6000


def test_streaming_compaction_injects_ledger(tiny_native_backend):
    wrapped = wrap_native_streaming(tiny_native_backend, window=64)
    assert wrapped is not None
    early = "The secret launch code is ZEBRA-42. "
    filler = "the quick brown fox jumps over the lazy dog. " * 120
    prompt = early + filler + "What is the secret launch code?"
    result = wrapped.generate(prompt, max_tokens=4, temperature=0.0)
    assert result.completion_tokens >= 1
    ledger = wrapped.last_stream["ledger"]
    assert ledger["evicted_tokens"] > 0
    assert ledger["injected_chars"] > 0
    assert wrapped.last_stream["kv_tokens_retained"] <= 64


def test_streaming_budget_refuses_overflow(tiny_native_backend):
    wrapped = wrap_native_streaming(tiny_native_backend, stream_budget=64, window=32)
    assert wrapped is not None
    with pytest.raises(Exception):
        wrapped.generate("the quick brown fox " * 40, max_tokens=10, temperature=0.0)
