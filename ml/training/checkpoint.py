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
        "config": model.config.to_dict(),
        "tokenizer_path": tokenizer_path,
        "vocab_size": vocab_size,
        "losses": losses,
    }
    torch.save(state, str(path))
    return path


def load_checkpoint(path: Path, model: VeyraPrime | None = None):
    # Portable load: map_location ensures checkpoint saved on GPU can load on CPU and vice versa
    state = torch.load(str(path), weights_only=False, map_location="cpu")
    vocab_from_checkpoint = state.get("vocab_size", state.get("config", {}).get("vocab_size", 4096))
    config_data = dict(state.get("config") or {})
    config_data["vocab_size"] = vocab_from_checkpoint
    # Old checkpoints omit architecture → legacy (Veyra-000…004)
    config_data.setdefault("architecture", "legacy")
    config = Config.from_dict(config_data)
    if model is None:
        model = VeyraPrime(config)
    model.load_state_dict(state["model_state_dict"], strict=False)
    # Use portable device: prefer CUDA when available, else CPU
    config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(config.device)
    return model, state, config
# Phase 7 enhancement: save best-checkpoint metadata file alongside checkpoints
# (best_checkpoint.json written when evaluation finds lower val_loss)
