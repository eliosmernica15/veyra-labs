#!/usr/bin/env python3
"""Checkpoint load/save utilities with compatibility validation and multi-architecture support."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple
import torch

from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
from ml.models.transformer import VeyraPrime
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
            "architecture_version": "veyra-004",
            "vocab_size": cfg.vocab_size,
            "context_length": cfg.context_length,
            "embed_dim": cfg.embed_dim,
            "num_layers": cfg.num_layers,
            "num_heads": cfg.num_heads,
            "hidden_dim": cfg.hidden_dim,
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
    torch.save(state, str(path))
    return path


def load_checkpoint(path: Path, model: Optional[VeyraPrime | Veyra005ForCausalLM] = None) -> Tuple[Any, dict, Any]:
    loaded_model, state, config = load_any_checkpoint(path)
    if model is not None:
        model.load_state_dict(loaded_model.state_dict(), strict=False)
        model.to(loaded_model.device)
        return model, state, config
    return loaded_model, state, config
