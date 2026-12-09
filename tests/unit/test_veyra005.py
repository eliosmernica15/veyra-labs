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
