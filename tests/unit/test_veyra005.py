#!/usr/bin/env python3
"""Unit tests for Veyra-005 architecture, coherence gate, and training schedule helpers."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ml.evaluation.coherence import (
    COHERENCE_PROMPTS,
    evaluate_coherence_suite,
    is_readable,
    pass_coherence_gate,
    repetition_rate,
)
from ml.models.transformer import Config, VeyraPrime, count_parameters
from ml.training.train_loop import _cosine_warmup_lambda


def test_veyra005_param_count_positive_and_tied():
    cfg = Config(
        vocab_size=128,
        context_length=64,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        hidden_dim=128,
        architecture="veyra005",
        dropout=0.0,
    )
    model = VeyraPrime(cfg)
    assert count_parameters(model) == sum(p.numel() for p in model.parameters())
    assert model.lm_head.weight.data_ptr() == model.tok_embed.weight.data_ptr()
    assert model.pos_embed is None


def test_cosine_warmup_schedule_shape():
    assert _cosine_warmup_lambda(0, warmup_steps=10, total_steps=100, min_lr_ratio=0.1) == 1e-8
    mid_warmup = _cosine_warmup_lambda(5, warmup_steps=10, total_steps=100, min_lr_ratio=0.1)
    assert 0.4 < mid_warmup < 0.6
    end = _cosine_warmup_lambda(100, warmup_steps=10, total_steps=100, min_lr_ratio=0.1)
    assert math.isclose(end, 0.1, rel_tol=1e-6)
    peak = _cosine_warmup_lambda(10, warmup_steps=10, total_steps=100, min_lr_ratio=0.1)
    assert math.isclose(peak, 1.0, rel_tol=1e-6)


def test_readability_and_repetition_helpers():
    assert is_readable("Hello world from Veyra")
    assert not is_readable("")
    assert not is_readable("!!!")
    assert repetition_rate("a b c a b c a b c") > 0.0


def test_coherence_suite_runs_on_tiny_veyra005(tmp_path):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel()
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(add_prefix_space=True)
    trainer = trainers.BpeTrainer(vocab_size=200, special_tokens=["</s>", "<pad>", "<unk>"])
    train_file = tmp_path / "tok.txt"
    train_file.write_text("The quick brown fox jumps over the lazy dog. " * 40, encoding="utf-8")
    tok.train([str(train_file)], trainer)
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    tokenizer = Tokenizer.from_file(str(tok_path))

    cfg = Config(
        vocab_size=tokenizer.get_vocab_size(),
        context_length=64,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        hidden_dim=128,
        architecture="veyra005",
        dropout=0.0,
    )
    model = VeyraPrime(cfg)
    metrics = evaluate_coherence_suite(
        model,
        tokenizer,
        max_new_tokens=8,
        prompts=COHERENCE_PROMPTS[:4],
        seed=0,
    )
    assert metrics["prompt_count"] == 4
    assert 0.0 <= metrics["readable_fraction"] <= 1.0
    passed, failures = pass_coherence_gate(
        metrics,
        min_readable_fraction=0.0,
        max_eos_spam_fraction=1.0,
        max_mean_repetition=1.0,
        min_mean_length=0.0,
        max_mean_eos_probability=1.0,
    )
    assert passed
    assert failures == []


def test_legacy_checkpoint_config_defaults_architecture():
    cfg = Config.from_dict({
        "vocab_size": 32,
        "context_length": 16,
        "embed_dim": 32,
        "num_layers": 1,
        "num_heads": 4,
        "hidden_dim": 64,
    })
    assert cfg.architecture == "legacy"
    model = VeyraPrime(cfg)
    x = torch.randint(0, 32, (1, 8))
    logits = model(x)
    assert logits.shape == (1, 8, 32)


def test_veyra005_cached_greedy_matches_full_and_preserves_rng_and_mode():
    cfg = Config(vocab_size=32, context_length=12, embed_dim=32, num_layers=2,
                 num_heads=4, num_kv_heads=2, hidden_dim=64, architecture="veyra005", dropout=0)
    torch.manual_seed(123)
    model = VeyraPrime(cfg).train()
    tokens = torch.tensor([[1, 2, 3]])
    initial_rng = torch.random.get_rng_state().clone()
    cached = model.generate(tokens, max_new_tokens=7, temperature=0, use_cache=True, seed=4)
    assert model.training and torch.equal(torch.random.get_rng_state(), initial_rng)
    full = model.generate(tokens, max_new_tokens=7, temperature=0, use_cache=False, seed=4)
    assert torch.equal(cached, full)
    overflow_cached = model.generate(tokens, max_new_tokens=14, temperature=0, use_cache=True, seed=4)
    overflow_full = model.generate(tokens, max_new_tokens=14, temperature=0, use_cache=False, seed=4)
    assert torch.equal(overflow_cached, overflow_full)


def test_veyra005_checkpoint_roundtrip_and_strict_state(tmp_path):
    import pytest
    from ml.training.checkpoint import load_checkpoint, save_checkpoint
    cfg = Config(vocab_size=32, context_length=16, embed_dim=32, num_layers=1,
                 num_heads=4, num_kv_heads=2, hidden_dim=64, architecture="veyra005", dropout=0)
    model = VeyraPrime(cfg)
    path = tmp_path / "candidate.pt"
    save_checkpoint(path, model, None, 1, "test-only-tokenizer.json", 32)
    loaded, _, restored = load_checkpoint(path)
    assert restored.architecture == "veyra005" and restored.num_kv_heads == 2
    assert all(torch.equal(model.state_dict()[k], loaded.state_dict()[k].cpu()) for k in model.state_dict())
    state = torch.load(path, weights_only=True)
    state["model_state_dict"].pop("blocks.0.attn.q_proj.weight")
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_checkpoint(path)


def test_tracked_legacy_root_checkpoints_load_strictly():
    from ml.training.checkpoint import load_checkpoint
    paths = sorted(Path("checkpoints").glob("*.pt"))
    assert len(paths) >= 6
    for path in paths:
        model, _, config = load_checkpoint(path)
        assert config.architecture == "legacy"
        assert model(torch.zeros((1, 2), dtype=torch.long, device=config.device)).shape[-1] == config.vocab_size


def test_coherence_gate_rejects_unknown_or_nonfinite_eos_probability():
    metrics = {"readable_fraction": 1, "eos_spam_fraction": 0,
               "mean_repetition_rate": 0, "mean_generated_length": 10}
    for invalid in [float("nan"), float("inf"), None, True]:
        passed, reasons = pass_coherence_gate({**metrics, "mean_eos_probability": invalid})
        assert not passed and any("unavailable" in reason for reason in reasons)
