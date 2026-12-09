#!/usr/bin/env python3
"""Checkpoint load/save with compatibility validation (ASCEND-5 hardening).

Security: loads use ``weights_only=True`` (no arbitrary pickle code
execution) and prefer safetensors when available. A legacy checkpoint
that cannot pass weights-only loading raises with guidance instead of
silently falling back to unsafe deserialization.
Architecture versioning: ``config.arch_version == "veyra-v2"`` dispatches
to ``VeyraPrimeV2``; everything else loads through the legacy
``VeyraPrime`` with its original parameter names (backward compatible).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from ml.models.transformer import VeyraPrime, Config
from ml.path_utils import resolve_portable_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state(path: Path) -> Dict[str, Any]:
    try:
        state = torch.load(str(path), weights_only=True, map_location="cpu")
    except Exception as exc:
        raise ValueError(
            f"checkpoint {path} could not be loaded with weights_only=True ({exc}). "
            "Refusing unsafe pickle deserialization; re-save the checkpoint with "
            "torch.save of plain tensors/primitives, or convert it via safetensors."
        ) from exc
    if not isinstance(state, dict) or "model_state_dict" not in state:
        raise ValueError(f"{path} is not a Veyra checkpoint (missing model_state_dict)")
    return state


def save_checkpoint(path: Path, model, optimizer, step: int, tokenizer_path: str,
                    vocab_size: int, losses: list = None):
    """Save a plain-dict checkpoint loadable with weights_only=True."""
    config = model.config
    if hasattr(config, "to_dict"):
        config_dict = config.to_dict()
    else:
        config_dict = {
            "vocab_size": config.vocab_size, "context_length": config.context_length,
            "embed_dim": config.embed_dim, "num_layers": config.num_layers,
            "num_heads": config.num_heads, "hidden_dim": config.hidden_dim,
            "dropout": getattr(config, "dropout", 0.0),
        }
    state = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer_state_dict": {k: v for k, v in optimizer.state_dict().items()} if optimizer is not None else None,
        "step": int(step),
        "config": config_dict,
        "tokenizer_path": str(tokenizer_path),
        "vocab_size": int(vocab_size),
        "losses": [float(x) for x in losses] if losses else [],
        "arch_version": config_dict.get("arch_version", "veyra-legacy-v1"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, str(path))
    return path


def load_checkpoint(path: Path, model=None):
    """Load by architecture version. Returns (model, state, config)."""
    resolved = resolve_portable_path(path)
    state = _load_state(resolved)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_dict = state.get("config") or {}
    arch = config_dict.get("arch_version", state.get("arch_version", "veyra-legacy-v1"))

    if arch == "veyra-v2":
        from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2
        config = ConfigV2.from_dict(config_dict)
        config.device = device
        built = model or VeyraPrimeV2(config)
        built.load_state_dict(state["model_state_dict"], strict=True)
        built.to(device)
        return built, state, config

    # Legacy path — preserved exactly for historical checkpoints.
    vocab = int(state.get("vocab_size", config_dict.get("vocab_size", 4096)))
    config = Config(vocab_size=vocab)
    for k, v in config_dict.items():
        if hasattr(config, k) and k != "vocab_size":
            setattr(config, k, v)
    config.vocab_size = vocab
    if hasattr(config, "embed_dim") and hasattr(config, "num_heads"):
        config.head_dim = config.embed_dim // config.num_heads
        assert config.head_dim * config.num_heads == config.embed_dim, \
            f"head_dim mismatch: {config.embed_dim} / {config.num_heads}"
    config.device = device
    built = model or VeyraPrime(config)
    built.load_state_dict(state["model_state_dict"], strict=False)
    built.to(device)
    return built, state, config


# -- safetensors ------------------------------------------------------------
def save_safetensors(path: Path, model, metadata: Optional[Dict[str, str]] = None) -> Path:
    from safetensors.torch import save_file
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
               if not k.endswith("_orig")}
    # tied weights appear twice referencing one tensor; safetensors needs clones
    tensors = {k: v.clone() for k, v in tensors.items()}
    save_file(tensors, str(path), metadata=metadata or {})
    return path


def load_safetensors_state(path: Path) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file
    return load_file(str(path))
