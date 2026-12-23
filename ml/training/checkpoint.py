#!/usr/bin/env python3
"""Checkpoint load/save utilities with compatibility validation."""
from __future__ import annotations

from pathlib import Path, PosixPath, WindowsPath
from typing import Any

import torch
from torch.serialization import safe_globals

from ml.models.transformer import Config, VeyraPrime
from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2

# Legacy Veyra checkpoints stored pathlib/device objects next to tensors.
# Allow only those inert reconstructors; arbitrary pickled code is rejected.
_LEGACY_SAFE_GLOBALS = [Path, PosixPath, WindowsPath, torch.device]


def load_checkpoint_state(path: Path) -> dict[str, Any]:
    """Load a checkpoint with ``weights_only=True``; never execute pickled code."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        with safe_globals(_LEGACY_SAFE_GLOBALS):
            state = torch.load(str(path), weights_only=True, map_location="cpu")
    except Exception as exc:
        raise ValueError(
            f"unsafe Veyra checkpoint: weights-only load failed for {path}: {exc}"
        ) from exc
    if not isinstance(state, dict):
        raise ValueError(f"unsafe Veyra checkpoint: expected a state dictionary in {path}")
    return state


def _recorded_arch_version(config_data: dict[str, Any], state: dict[str, Any]) -> str:
    return str(config_data.get("arch_version") or state.get("arch_version") or "").lower()


def _looks_like_v2(state_dict: dict[str, Any] | None) -> bool:
    """Recognize VeyraPrimeV2 parameter names when metadata predates arch_version."""
    keys = set(state_dict or {})
    return (
        any(key.startswith("final_norm.") for key in keys)
        and any(key.startswith("blocks.") for key in keys)
        and (
            any(".ffn.w1." in key for key in keys)
            or any(".attn_norm." in key for key in keys)
        )
    )


def save_checkpoint(path: Path, model: VeyraPrime | VeyraPrimeV2, optimizer, step: int, tokenizer_path: str, vocab_size: int, losses: list = None):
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


def load_checkpoint(path: Path, model: VeyraPrime | VeyraPrimeV2 | None = None):
    state = load_checkpoint_state(path)
    vocab_from_checkpoint = state.get("vocab_size", state.get("config", {}).get("vocab_size", 4096))
    config_data = dict(state.get("config") or {})
    config_data["vocab_size"] = vocab_from_checkpoint
    model_state = state.get("model_state_dict") or {}

    # V2 checkpoints are versioned in metadata; older ones are recognized by
    # their parameter names. V1/legacy/005/007/008 dispatch is unchanged.
    if _recorded_arch_version(config_data, state).startswith("veyra-v2") or _looks_like_v2(model_state):
        config_v2 = ConfigV2.from_dict(config_data)
        if not isinstance(model, VeyraPrimeV2):
            model = VeyraPrimeV2(config_v2)
        model.load_state_dict(model_state, strict=False)
        if config_v2.tie_weights:
            model.lm_head.weight = model.tok_embed.weight
        config_v2.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(config_v2.device)
        return model, state, config_v2

    config = Config.from_checkpoint(config_data, list(model_state.keys()))
    if model is None:
        model = VeyraPrime(config)
    model.load_state_dict(model_state, strict=False)
    # Use portable device: prefer CUDA when available, else CPU
    config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(config.device)
    return model, state, config
# Phase 7 enhancement: save best-checkpoint metadata file alongside checkpoints
# (best_checkpoint.json written when evaluation finds lower val_loss)
