#!/usr/bin/env python3
"""Checkpoint load/save utilities with compatibility validation and multi-architecture support."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple
import torch

from ml.models.loader import save_safetensors_checkpoint
from ml.models.transformer import Config, VeyraPrime
from ml.models.veyra005 import Veyra005Config, Veyra005ForCausalLM


def save_checkpoint(
    path: Path,
    model: VeyraPrime | Veyra005ForCausalLM,
    optimizer: Any,
    step: int,
    tokenizer_path: str,
    vocab_size: int,
    losses: Optional[list] = None,
    tokenizer_sha256: Optional[str] = None,
) -> Path:
    cfg = model.config
    if isinstance(cfg, Veyra005Config):
        config_dict = cfg.to_dict()
    else:
        config_dict = {
            "architecture_version": getattr(cfg, "architecture_version", "veyra-004"),
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "embed_dim": cfg.embed_dim,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
            "hidden_dim": cfg.hidden_dim,
            "dropout": getattr(cfg, "dropout", 0.1),
            "positional_encoding": getattr(cfg, "positional_encoding", "learned"),
            "normalization": getattr(cfg, "normalization", "layernorm"),
            "feed_forward_type": getattr(cfg, "feed_forward_type", "gelu"),
            "num_kv_heads": getattr(cfg, "num_kv_heads", cfg.num_heads),
        }
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "config": config_dict,
        "tokenizer_path": tokenizer_path,
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": vocab_size,
        "losses": losses,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".safetensors":
        return save_safetensors_checkpoint(
            path,
            model,
            metadata={k: v for k, v in state.items() if k not in ("model_state_dict", "optimizer_state_dict")},
            optimizer_state=state["optimizer_state_dict"],
            overwrite=True,
        )
    with path.open("xb") as checkpoint_file:
        torch.save(state, checkpoint_file)
    return path


def load_checkpoint(path: Path, model: Optional[VeyraPrime | Veyra005ForCausalLM] = None) -> Tuple[Any, dict, Any]:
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
