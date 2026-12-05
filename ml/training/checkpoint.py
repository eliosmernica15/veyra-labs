#!/usr/bin/env python3
"""Checkpoint load/save utilities with compatibility validation."""
from __future__ import annotations

from pathlib import Path
import torch
from ml.models.transformer import VeyraPrime, Config


def save_checkpoint(path: Path, model: VeyraPrime, optimizer, step: int, tokenizer_path: str, vocab_size: int, losses: list = None):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "config": {
            "vocab_size": model.config.vocab_size,
            "context_length": model.config.context_length,
            "embed_dim": model.config.embed_dim,
            "num_layers": model.config.num_layers,
            "num_heads": model.config.num_heads,
            "hidden_dim": model.config.hidden_dim,
            "dropout": model.config.dropout,
            "positional_encoding": getattr(model.config, "positional_encoding", "learned"),
            "normalization": getattr(model.config, "normalization", "layernorm"),
            "feed_forward_type": getattr(model.config, "feed_forward_type", "gelu"),
            "num_kv_heads": getattr(model.config, "num_kv_heads", model.config.num_heads),
            **(
                {"architecture_version": model.config.architecture_version}
                if hasattr(model.config, "architecture_version")
                else {}
            ),
        },
        "tokenizer_path": tokenizer_path,
        "vocab_size": vocab_size,
        "losses": losses,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as checkpoint_file:
        torch.save(state, checkpoint_file)
    return path


def load_checkpoint(path: Path, model: VeyraPrime | None = None):
    # Portable load: map_location ensures checkpoint saved on GPU can load on CPU and vice versa
    state = torch.load(str(path), weights_only=True, map_location="cpu")
    checkpoint_config = state.get("config", {})
    vocab_from_checkpoint = state.get("vocab_size", checkpoint_config.get("vocab_size", 4096))
    # Older checkpoints predate these architecture switches and must retain the
    # state-dict layout used by their original model implementation.
    config_values = {
        key: checkpoint_config[key]
        for key in (
            "context_length", "embed_dim", "num_layers", "num_heads", "hidden_dim",
            "dropout", "positional_encoding", "normalization", "feed_forward_type",
            "num_kv_heads", "architecture_version",
        )
        if key in checkpoint_config
    }
    config_values["vocab_size"] = vocab_from_checkpoint
    config_values.setdefault("positional_encoding", "learned")
    config_values.setdefault("normalization", "layernorm")
    config_values.setdefault("feed_forward_type", "gelu")
    config_values.setdefault("num_kv_heads", checkpoint_config.get("num_heads", 4))
    config = Config(**config_values)
    # Ensure vocab size from dataset is preserved
    config.vocab_size = vocab_from_checkpoint
    # Recompute derived value when embed_dim/num_heads changed via setattr
    if hasattr(config, 'embed_dim') and hasattr(config, 'num_heads'):
        config.head_dim = config.embed_dim // config.num_heads
        assert config.head_dim * config.num_heads == config.embed_dim, f"head_dim mismatch: {config.embed_dim} / {config.num_heads}"
    if model is None:
        model = VeyraPrime(config)
    model.load_state_dict(state["model_state_dict"], strict=True)
    # Use portable device: prefer CUDA when available, else CPU
    config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Ensure vocab consistency
    if vocab_from_checkpoint != config.vocab_size:
        config.vocab_size = vocab_from_checkpoint  # force match
    model.to(config.device)
    return model, state, config
# Phase 7 enhancement: save best-checkpoint metadata file alongside checkpoints
# (best_checkpoint.json written when evaluation finds lower val_loss)
