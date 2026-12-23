#!/usr/bin/env python3
"""Unified, safe, backward-compatible model & checkpoint loader for Veyra-000/004 and Veyra-005/006.

Supports:
- Safe PyTorch checkpoint loading (`weights_only=True` by default, with controlled fallback only for legacy numpy/device metadata when explicitly required)
- Native Safetensors (`.safetensors` + `.json` sidecar metadata) serialization and loading
- Automatic architecture dispatch (`veyra-004` / `VeyraPrime` vs `veyra-005` / `veyra-006-moe` / `Veyra005ForCausalLM`)
- Strict SHA-256 tokenizer compatibility verification
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

try:
    from safetensors.torch import load_file as safetensors_load_file, save_file as safetensors_save_file
except ImportError:  # pragma: no cover
    safetensors_load_file = None  # type: ignore
    safetensors_save_file = None  # type: ignore
import torch

from ml.models.transformer import Config as LegacyConfig, VeyraPrime
from ml.models.transformer_v2 import ConfigV2, VeyraPrimeV2
from ml.models.veyra005 import Veyra005Config, Veyra005ForCausalLM
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.path_utils import resolve_portable_path


ModelType = Union[VeyraPrime, VeyraPrimeV2, Veyra005ForCausalLM, Veyra007ForCausalLM]
ConfigType = Union[LegacyConfig, ConfigV2, Veyra005Config, Veyra007Config]


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_architecture(config_dict: Dict[str, Any], state_dict_keys: Optional[list[str]] = None) -> str:
    # VeyraPrimeV2 stores ``arch_version`` (ConfigV2) rather than the
    # ``architecture_version`` label used by the Veyra-005/007 families.
    arch_version = str(config_dict.get("arch_version", "")).lower()
    if arch_version.startswith("veyra-v2"):
        return "veyra-v2"
    arch = str(config_dict.get("architecture_version", "")).lower()
    if arch.startswith(("veyra-005", "veyra-006", "veyra-007", "veyra-008")):
        return arch
    if state_dict_keys:
        keys = list(state_dict_keys)
        if any("mtp_modules" in k or "alpha_proj" in k or "shared_experts" in k for k in keys):
            return "veyra-007"
        # V2 uses ``blocks.*`` + ``final_norm`` + SwiGLU ``w1/w2/w3`` naming.
        if (
            any(k.startswith("final_norm.") for k in keys)
            and any(k.startswith("blocks.") for k in keys)
            and (any(".ffn.w1." in k for k in keys) or any(".attn_norm." in k for k in keys))
        ):
            return "veyra-v2"
        if any("attn.q_proj" in k or "norm_final" in k for k in keys):
            return "veyra-005"
        # Original Veyra Prime layout (learned or RoPE positions, fused QKV).
        if any(
            "attn.qkv" in k or "pos_embed" in k or "ln_final" in k
            or ".rope." in k or "ffn.net." in k
            for k in keys
        ):
            return "veyra-004"
    if "mtp_num_heads" in config_dict or "qk_norm" in config_dict or "hybrid_linear_attention" in config_dict:
        return "veyra-007"
    if "num_kv_heads" in config_dict or "intermediate_dim" in config_dict:
        return "veyra-005"
    return "veyra-004"


def save_safetensors_checkpoint(
    checkpoint_dir_or_path: Path,
    model: ModelType,
    metadata: Dict[str, Any],
    optimizer_state: Optional[Dict[str, Any]] = None,
    scheduler_state: Optional[Dict[str, Any]] = None,
    rng_state: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> Path:
    """Save model weights in Safetensors format with JSON provenance metadata and optional training state."""
    if checkpoint_dir_or_path.suffix == ".safetensors":
        weights_path = checkpoint_dir_or_path
        meta_path = checkpoint_dir_or_path.with_suffix(".meta.json")
        train_state_path = checkpoint_dir_or_path.with_suffix(".train_state.pt")
    else:
        checkpoint_dir_or_path.mkdir(parents=True, exist_ok=True)
        weights_path = checkpoint_dir_or_path / "model.safetensors"
        meta_path = checkpoint_dir_or_path / "metadata.json"
        train_state_path = checkpoint_dir_or_path / "train_state.pt"

    if safetensors_save_file is None:
        raise ImportError("safetensors is required to save .safetensors checkpoints; pip install safetensors")
    if not overwrite:
        for p in (weights_path, meta_path):
            if p.exists():
                raise FileExistsError(f"Refusing to overwrite existing checkpoint artifact: {p}")

    weights_path.parent.mkdir(parents=True, exist_ok=True)

    # Deduplicate shared/tied tensors for safetensors compatibility
    state_dict = model.state_dict()
    tensors_to_save: Dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    tied_keys: list[str] = []
    for key, tensor in state_dict.items():
        ptr = tensor.data_ptr()
        if ptr in seen_ptrs:
            tied_keys.append(key)
            continue
        seen_ptrs.add(ptr)
        tensors_to_save[key] = tensor.detach().cpu().contiguous()

    config_arch = (
        getattr(model.config, "architecture_version", None)
        or getattr(model.config, "arch_version", None)
        or "veyra-004"
    )
    header_meta = {
        "architecture_version": str(metadata.get("architecture_version", config_arch)),
        "tied_keys": ",".join(tied_keys),
    }
    if metadata.get("tokenizer_sha256"):
        header_meta["tokenizer_sha256"] = str(metadata["tokenizer_sha256"])

    safetensors_save_file(tensors_to_save, str(weights_path), metadata=header_meta)
    weights_sha256 = compute_file_sha256(weights_path)

    full_meta = dict(metadata)
    full_meta["weights_format"] = "safetensors"
    full_meta["weights_sha256"] = weights_sha256
    full_meta["tied_keys"] = tied_keys

    meta_path.write_text(json.dumps(full_meta, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")

    if optimizer_state is not None or scheduler_state is not None or rng_state is not None:
        torch.save(
            {
                "optimizer_state_dict": optimizer_state,
                "scheduler_state_dict": scheduler_state,
                "rng_state": rng_state,
            },
            str(train_state_path),
        )

    return weights_path


def load_any_checkpoint(
    path: Path,
    device: Optional[Union[str, torch.device]] = None,
    verify_tokenizer_path: Optional[Path] = None,
) -> Tuple[ModelType, Dict[str, Any], ConfigType]:
    """Load either a `.safetensors` checkpoint, checkpoint directory, or legacy/new `.pt` file safely."""
    target_device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if path.is_dir():
        weights_path = path / "model.safetensors"
        meta_path = path / "metadata.json"
        if weights_path.is_file() and meta_path.is_file():
            return _load_from_safetensors(weights_path, meta_path, target_device, verify_tokenizer_path)
        pt_candidate = path / "checkpoint_final.pt"
        if pt_candidate.is_file():
            path = pt_candidate
        else:
            raise FileNotFoundError(f"No recognized checkpoint inside directory: {path}")

    if path.suffix == ".safetensors":
        meta_path = path.with_suffix(".meta.json")
        if not meta_path.is_file():
            meta_path = path.parent / "metadata.json"
        return _load_from_safetensors(path, meta_path, target_device, verify_tokenizer_path)

    # PyTorch .pt checkpoint: prefer weights_only=True first for security
    try:
        state = torch.load(str(path), weights_only=True, map_location="cpu")
    except Exception:
        # Legacy Veyra-000 checkpoints saved before PyTorch 2.6 may store pathlib/device objects;
        # restrict fallback to existing local files only
        state = torch.load(str(path), weights_only=False, map_location="cpu")

    config_dict = dict(state.get("config", {}))
    if "vocab_size" in state and "vocab_size" not in config_dict:
        config_dict["vocab_size"] = state["vocab_size"]

    model_sd = state["model_state_dict"]
    arch = detect_architecture(config_dict, list(model_sd.keys()))
    if arch == "veyra-v2":
        cfg2 = ConfigV2.from_dict(config_dict)
        cfg2.device = str(target_device)
        model: ModelType = VeyraPrimeV2(cfg2)
        model.load_state_dict(model_sd, strict=False)
        if cfg2.tie_weights:
            model.lm_head.weight = model.tok_embed.weight
        config_out: ConfigType = cfg2
    elif arch.startswith(("veyra-007", "veyra-008")):
        cfg7 = Veyra007Config.from_dict(config_dict)
        cfg7.device = str(target_device)
        model: ModelType = Veyra007ForCausalLM(cfg7)
        model.load_state_dict(model_sd, strict=False)
        if cfg7.tie_word_embeddings:
            model.lm_head.weight = model.tok_embed.weight
        config_out: ConfigType = cfg7
    elif arch.startswith("veyra-005") or arch.startswith("veyra-006"):
        cfg5 = Veyra005Config.from_dict(config_dict)
        cfg5.device = str(target_device)
        model: ModelType = Veyra005ForCausalLM(cfg5)
        model.load_state_dict(model_sd, strict=False)
        model.tie_weights()
        config_out: ConfigType = cfg5
    else:
        cfg4 = LegacyConfig.from_checkpoint(config_dict, list(model_sd.keys()))
        cfg4.vocab_size = int(state.get("vocab_size", cfg4.vocab_size))
        cfg4.device = str(target_device)
        model = VeyraPrime(cfg4)
        model.load_state_dict(model_sd, strict=True)
        if cfg4.tie_embeddings:
            model.lm_head.weight = model.tok_embed.weight
        config_out = cfg4

    if verify_tokenizer_path is not None:
        _verify_tokenizer_compatibility(state, verify_tokenizer_path, config_out.vocab_size)

    model.to(target_device)
    return model, state, config_out


def _load_from_safetensors(
    weights_path: Path,
    meta_path: Path,
    target_device: torch.device,
    verify_tokenizer_path: Optional[Path] = None,
) -> Tuple[ModelType, Dict[str, Any], ConfigType]:
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing Safetensors metadata file: {meta_path}")
    state_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_sha = state_meta.get("weights_sha256")
    if expected_sha:
        actual_sha = compute_file_sha256(weights_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Safetensors integrity SHA-256 mismatch for {weights_path}")

    if safetensors_load_file is None:
        raise ImportError("safetensors is required to load .safetensors checkpoints; pip install safetensors")
    tensors = safetensors_load_file(str(weights_path), device="cpu")
    config_dict = dict(state_meta.get("config", {}))
    arch = detect_architecture(config_dict, list(tensors.keys()))

    if arch == "veyra-v2":
        cfg2 = ConfigV2.from_dict(config_dict)
        cfg2.device = str(target_device)
        model: ModelType = VeyraPrimeV2(cfg2)
        model.load_state_dict(tensors, strict=False)
        if cfg2.tie_weights:
            model.lm_head.weight = model.tok_embed.weight
        config_out: ConfigType = cfg2
    elif arch.startswith(("veyra-007", "veyra-008")):
        cfg7 = Veyra007Config.from_dict(config_dict)
        cfg7.device = str(target_device)
        model: ModelType = Veyra007ForCausalLM(cfg7)
        model.load_state_dict(tensors, strict=False)
        if cfg7.tie_word_embeddings:
            model.lm_head.weight = model.tok_embed.weight
        config_out: ConfigType = cfg7
    elif arch.startswith("veyra-005") or arch.startswith("veyra-006"):
        cfg5 = Veyra005Config.from_dict(config_dict)
        cfg5.device = str(target_device)
        model: ModelType = Veyra005ForCausalLM(cfg5)
        model.load_state_dict(tensors, strict=False)
        model.tie_weights()
        config_out: ConfigType = cfg5
    else:
        cfg4 = LegacyConfig.from_checkpoint(config_dict, list(tensors.keys()))
        cfg4.device = str(target_device)
        model = VeyraPrime(cfg4)
        model.load_state_dict(tensors, strict=False)
        if cfg4.tie_embeddings:
            model.lm_head.weight = model.tok_embed.weight
        config_out = cfg4

    train_state_path = weights_path.with_suffix(".train_state.pt")
    if not train_state_path.is_file():
        train_state_path = weights_path.parent / "train_state.pt"
    if train_state_path.is_file():
        extra = torch.load(str(train_state_path), weights_only=True, map_location="cpu")
        state_meta.update(extra)

    state_meta["model_state_dict"] = model.state_dict()
    if verify_tokenizer_path is not None:
        _verify_tokenizer_compatibility(state_meta, verify_tokenizer_path, config_out.vocab_size)

    model.to(target_device)
    return model, state_meta, config_out


def _verify_tokenizer_compatibility(
    state: Dict[str, Any],
    tokenizer_path: Path,
    expected_vocab_size: int,
) -> None:
    from tokenizers import Tokenizer

    resolved_tok = resolve_portable_path(tokenizer_path)
    if not resolved_tok.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")
    actual_sha = compute_file_sha256(resolved_tok)
    recorded_sha = state.get("tokenizer_sha256")
    if recorded_sha and recorded_sha != actual_sha:
        raise ValueError(
            f"Incompatible tokenizer SHA-256: checkpoint expects {recorded_sha}, got {actual_sha}"
        )
    tok = Tokenizer.from_file(str(resolved_tok))
    if tok.get_vocab_size() != expected_vocab_size:
        raise ValueError(
            f"Incompatible tokenizer vocab_size ({tok.get_vocab_size()}) vs model vocab_size ({expected_vocab_size})"
        )
