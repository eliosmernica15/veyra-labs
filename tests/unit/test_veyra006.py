#!/usr/bin/env python3
"""Tests for Veyra-006 advanced stack."""
from __future__ import annotations

import math
from pathlib import Path

import torch

from ml.inference.tool_calling import parse_tool_calls, strip_tool_blocks
from ml.models.transformer import Config, VeyraPrime, count_parameters
from ml.retrieval.rag import LocalTextIndex, build_rag_prompt
from ml.training.dpo import dpo_loss, sequence_logprobs


def test_veyra006_moe_forward_and_stream():
    cfg = Config(
        vocab_size=64,
        context_length=32,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        hidden_dim=128,
        architecture="veyra006",
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        rope_scale=2.0,
        dropout=0.0,
    )
    model = VeyraPrime(cfg)
    assert cfg.is_modern
    assert count_parameters(model) > 0
    x = torch.randint(0, 64, (2, 8))
    logits = model(x)
    assert logits.shape == (2, 8, 64)
    idx = torch.tensor([[1, 2, 3]])
    tokens = list(model.generate_stream(idx, max_new_tokens=3, temperature=0.9, seed=1))
    assert len(tokens) == 3
    assert tokens[-1][1].shape[1] == 6


def test_tool_call_parsing():
    text = (
        'Sure. <<<TOOL>>>{"name":"read_file","arguments":{"path":"README.md"}}<<<END_TOOL>>> '
        "Then I will summarize."
    )
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments["path"] == "README.md"
    assert "TOOL" not in strip_tool_blocks(text)


def test_rag_index_search(tmp_path):
    doc = tmp_path / "note.md"
    doc.write_text("# Gravity\nGravity pulls masses together.\n", encoding="utf-8")
    index = LocalTextIndex()
    assert index.add_file(doc) >= 1
    hits = index.search("What is gravity?", top_k=2)
    assert hits
    prompt = build_rag_prompt("What is gravity?", hits)
    assert "Context:" in prompt
    assert "Instruction: What is gravity?" in prompt


def test_dpo_loss_runs_on_tiny_policy():
    cfg = Config(
        vocab_size=32,
        context_length=16,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        hidden_dim=64,
        architecture="veyra006",
        use_moe=False,
        dropout=0.0,
    )
    policy = VeyraPrime(cfg)
    reference = VeyraPrime(cfg)
    reference.load_state_dict(policy.state_dict())
    for p in reference.parameters():
        p.requires_grad_(False)
    chosen_ids = torch.randint(0, 32, (2, 16))
    rejected_ids = torch.randint(0, 32, (2, 16))
    chosen_labels = chosen_ids.clone()
    rejected_labels = rejected_ids.clone()
    chosen_labels[:, :4] = -1
    rejected_labels[:, :4] = -1
    batch = {
        "chosen_ids": chosen_ids,
        "chosen_labels": chosen_labels,
        "rejected_ids": rejected_ids,
        "rejected_labels": rejected_labels,
    }
    loss, metrics = dpo_loss(policy, reference, batch, beta=0.1)
    assert math.isfinite(float(loss.item()))
    assert "preference_accuracy" in metrics
    # gradient path
    loss.backward()
    assert any(p.grad is not None for p in policy.parameters() if p.requires_grad)


def test_sequence_logprobs_masks_ignore_index():
    cfg = Config(
        vocab_size=32,
        context_length=8,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        hidden_dim=64,
        architecture="veyra005",
        dropout=0.0,
    )
    model = VeyraPrime(cfg)
    ids = torch.randint(0, 32, (1, 8))
    labels = ids.clone()
    labels[:, :3] = -1
    values = sequence_logprobs(model, ids, labels)
    assert values.shape == (1,)
