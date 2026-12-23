#!/usr/bin/env python3
"""Checkpoint load/save utilities with compatibility validation."""
from __future__ import annotations

from pathlib import Path, PosixPath, WindowsPath
from typing import Any

import torch
from torch.serialization import safe_globals

from ml.models.loader import detect_architecture, load_any_checkpoint
from ml.models.transformer import Config, VeyraPrime
from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2
from ml.models.veyra005 import Veyra005Config, Veyra005ForCausalLM
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM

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


def _tie_model_weights(model, config_out) -> None:
    """Re-tie output embeddings after loading, mirroring ``ml.models.loader``."""
    if isinstance(config_out, ConfigV2) and config_out.tie_weights:
        model.lm_head.weight = model.tok_embed.weight
    elif isinstance(config_out, (Veyra005Config, Veyra007Config)) and config_out.tie_word_embeddings:
        if isinstance(model, Veyra005ForCausalLM):
            model.tie_weights()
        elif hasattr(model, "lm_head") and hasattr(model, "tok_embed"):
            model.lm_head.weight = model.tok_embed.weight
    elif isinstance(config_out, Config) and config_out.tie_embeddings:
        model.lm_head.weight = model.tok_embed.weight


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


def load_checkpoint(
    path: Path,
    model: VeyraPrime | VeyraPrimeV2 | Veyra005ForCausalLM | Veyra007ForCausalLM | None = None,
):
    path = Path(path)
    # Safetensors checkpoint directories use a JSON sidecar rather than pickle;
    # load_any_checkpoint validates their SHA-256 and reads train_state safely.
    if path.is_dir() or path.suffix == ".safetensors":
        return load_any_checkpoint(path)

    state = load_checkpoint_state(path)
    vocab_from_checkpoint = state.get("vocab_size", state.get("config", {}).get("vocab_size", 4096))
    config_data = dict(state.get("config") or {})
    config_data["vocab_size"] = vocab_from_checkpoint
    model_state = state.get("model_state_dict") or {}
    model_keys = list(model_state.keys())

    # Dispatch versioned checkpoints to their real architecture so state_dict
    # shapes (e.g. intermediate_dim) match; V2 metadata predating arch_version
    # is still recognized from parameter names.
    arch = detect_architecture(config_data, model_keys)
    if arch == "veyra-v2" or _looks_like_v2(model_state):
        config_out = ConfigV2.from_dict(config_data)
        if not isinstance(model, VeyraPrimeV2):
            model = VeyraPrimeV2(config_out)
    elif arch.startswith(("veyra-007", "veyra-008")):
        config_out = Veyra007Config.from_dict(config_data)
        if not isinstance(model, Veyra007ForCausalLM):
            model = Veyra007ForCausalLM(config_out)
    elif arch.startswith(("veyra-005", "veyra-006")):
        config_out = Veyra005Config.from_dict(config_data)
        if not isinstance(model, Veyra005ForCausalLM):
            model = Veyra005ForCausalLM(config_out)
    else:
        config_out = Config.from_checkpoint(config_data, model_keys)
        if not isinstance(model, VeyraPrime):
            model = VeyraPrime(config_out)

    model.load_state_dict(model_state, strict=False)
    _tie_model_weights(model, config_out)
    # Use portable device: prefer CUDA when available, else CPU
    config_out.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(config_out.device)
    return model, state, config_out
# Phase 7 enhancement: save best-checkpoint metadata file alongside checkpoints
# (best_checkpoint.json written when evaluation finds lower val_loss)
