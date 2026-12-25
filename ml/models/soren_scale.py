#!/usr/bin/env python3
"""Soren scaling-tier estimator - sizing only, never allocates model weights.

Every number is derived analytically from the existing ``Veyra007Config``
parameter formula (``ml/models/veyra007_008.py``) and the memory conventions in
``ml/models/scaling.py``:

- BF16 weights and gradients: 2 bytes per parameter.
- AdamW (mixed precision): 12 bytes per parameter (fp32 master copy + m + v).
- Activations: ``batch * seq * (10 * embed_dim + 4 * ffn_width_active)`` bytes
  per layer, plus ``batch * seq * vocab_size * 4`` logits bytes; with gradient
  checkpointing only layer-boundary activations are retained plus one active
  layer.
- KV cache: ``2 * kv_bearing_layers * batch * seq * num_kv_heads * head_dim *
  dtype_bytes``; hybrid Veyra-008 layers hold a constant recurrent state
  instead, which is reported separately.

"GB" values are binary gigabytes (GiB, 1024**3 bytes) to match the 1024-based
MB convention in ``scaling.py``. Tier specs are pure configuration objects:
this module never instantiates ``Veyra007ForCausalLM`` and holds no tensors.

Run ``python -m ml.models.soren_scale`` for the tier summary table.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from ml.models.soren import SOREN_3B_CONFIG, SOREN_MOE_350M_CONFIG
from ml.models.veyra007_008 import Veyra007Config

GIB = 1024 ** 3

_SOREN_COMMON: Dict[str, Any] = {
    "vocab_size": 32_768,
    "context_length": 8_192,
    "qk_norm": True,
    "tie_word_embeddings": True,
    "mtp_num_heads": 2,
    "mtp_loss_weight": 0.25,
}


def _spec(**overrides: Any) -> Veyra007Config:
    fields = dict(_SOREN_COMMON)
    fields.update(overrides)
    return Veyra007Config(**fields)


# Sizing specifications used by docs/soren/SOREN_SCALING_PLAN.md. They are pure
# configs: no weights, no checkpoints, no trained artifacts. Counts are printed
# by ``python -m ml.models.soren_scale`` and guarded by
# tests/unit/test_soren_scaling.py.
SOREN_3B_HYBRID_CONFIG: Veyra007Config = _spec(
    architecture_version="veyra-008-hybrid",
    embed_dim=2_048,
    num_layers=48,
    num_heads=16,
    num_kv_heads=4,
    intermediate_dim=8_192,
    hybrid_linear_attention=True,
    full_attn_interval=4,
)

SOREN_TIER_SPECS: Dict[str, Veyra007Config] = {
    # MoE-350M keeps the 125M backbone (ctx 2048, unlike the 8192 common below);
    # referenced directly so the tier and the public config cannot drift apart.
    "350m-moe-a145m": SOREN_MOE_350M_CONFIG,
    "3b-dense": SOREN_3B_CONFIG,
    "3b-hybrid": SOREN_3B_HYBRID_CONFIG,
    "3b-moe-a1b": _spec(
        embed_dim=2_048, num_layers=24, num_heads=16, num_kv_heads=4, intermediate_dim=2_048,
        num_shared_experts=1, num_routed_experts=8, num_experts_per_tok=2,
    ),
    "7b-dense": _spec(
        embed_dim=4_096, num_layers=32, num_heads=32, num_kv_heads=8, intermediate_dim=13_824,
    ),
    "7b-hybrid": _spec(
        architecture_version="veyra-008-hybrid",
        embed_dim=4_096, num_layers=32, num_heads=32, num_kv_heads=8, intermediate_dim=13_824,
        hybrid_linear_attention=True, full_attn_interval=4,
    ),
    "7b-moe-a2b": _spec(
        embed_dim=3_072, num_layers=28, num_heads=24, num_kv_heads=6, intermediate_dim=2_048,
        num_shared_experts=1, num_routed_experts=12, num_experts_per_tok=2,
    ),
    "14b-dense": _spec(
        embed_dim=5_120, num_layers=50, num_heads=40, num_kv_heads=8, intermediate_dim=13_824,
    ),
    "14b-hybrid": _spec(
        architecture_version="veyra-008-hybrid",
        embed_dim=5_120, num_layers=50, num_heads=40, num_kv_heads=8, intermediate_dim=13_824,
        hybrid_linear_attention=True, full_attn_interval=4,
    ),
    "30b-dense": _spec(
        embed_dim=6_144, num_layers=76, num_heads=48, num_kv_heads=8, intermediate_dim=16_384,
    ),
    "30b-hybrid": _spec(
        architecture_version="veyra-008-hybrid",
        embed_dim=6_144, num_layers=76, num_heads=48, num_kv_heads=8, intermediate_dim=16_384,
        hybrid_linear_attention=True, full_attn_interval=4,
    ),
    "30b-moe-a5b": _spec(
        embed_dim=4_096, num_layers=40, num_heads=32, num_kv_heads=8, intermediate_dim=2_048,
        num_shared_experts=1, num_routed_experts=28, num_experts_per_tok=2,
    ),
    "70b-dense": _spec(
        embed_dim=8_192, num_layers=80, num_heads=64, num_kv_heads=8, intermediate_dim=28_672,
    ),
    "70b-hybrid": _spec(
        architecture_version="veyra-008-hybrid",
        embed_dim=8_192, num_layers=80, num_heads=64, num_kv_heads=8, intermediate_dim=28_672,
        hybrid_linear_attention=True, full_attn_interval=4,
    ),
    "70b-moe-a13b": _spec(
        embed_dim=6_144, num_layers=48, num_heads=48, num_kv_heads=8, intermediate_dim=2_048,
        num_shared_experts=1, num_routed_experts=32, num_experts_per_tok=4,
    ),
    "research-moe-a26b": _spec(
        embed_dim=8_192, num_layers=64, num_heads=64, num_kv_heads=8, intermediate_dim=2_048,
        num_shared_experts=1, num_routed_experts=96, num_experts_per_tok=4,
    ),
}


def _gib(num_bytes: float) -> float:
    return round(num_bytes / GIB, 6)


def _kv_bearing_layers(config: Veyra007Config) -> int:
    """Layers that allocate a KV cache (full GQA layers; hybrid linear layers do not)."""
    return sum(1 for idx in range(config.num_layers) if config._is_full_attn_layer(idx))


def _active_ffn_width(config: Veyra007Config) -> int:
    """FFN width a token actually touches (shared + top-k experts, or the dense FFN)."""
    if config.num_routed_experts > 0:
        return (config.num_shared_experts + config.num_experts_per_tok) * config.intermediate_dim
    return config.intermediate_dim


def estimate_tier(
    config: Veyra007Config,
    *,
    batch_size: int = 1,
    seq_len: Optional[int] = None,
    gradient_checkpointing: bool = False,
) -> Dict[str, Any]:
    """Analytical memory/parameter profile for one Soren sizing spec.

    Never builds the model. Returns parameter counts plus BF16 weight,
    gradient, AdamW optimizer, activation, KV-cache and recurrent-state
    estimates in GiB (see the module docstring for the exact conventions).
    """
    seq = seq_len if seq_len is not None else config.context_length
    dtype_bytes = 2  # BF16

    params = config.param_estimate()
    active = config.active_params_per_token()

    weight_bytes = params * dtype_bytes
    gradient_bytes = params * dtype_bytes
    # AdamW keeps fp32 master weights + m + v under mixed precision: 12 bytes/param.
    optimizer_bytes = params * 12

    ffn_width = _active_ffn_width(config)
    per_layer_tokens = batch_size * seq * (10 * config.embed_dim + 4 * ffn_width) * dtype_bytes
    if gradient_checkpointing:
        activation_bytes = batch_size * seq * config.embed_dim * dtype_bytes * config.num_layers
        activation_bytes += per_layer_tokens
    else:
        activation_bytes = per_layer_tokens * config.num_layers
    # Logits: (B, S, V) in fp32, matching scaling.py.
    activation_bytes += batch_size * seq * config.vocab_size * 4

    kv_layers = _kv_bearing_layers(config)
    kv_per_token_bytes = 2 * kv_layers * batch_size * config.num_kv_heads * config.head_dim * dtype_bytes
    kv_at_context_bytes = kv_per_token_bytes * seq

    # Hybrid Gated-Delta layers keep a constant fp32 (B, H, head_dim, head_dim) state.
    linear_layers = config.num_layers - kv_layers
    recurrent_bytes = (
        linear_layers * batch_size * config.num_heads * config.head_dim * config.head_dim * 4
    )

    training_state_bytes = weight_bytes + gradient_bytes + optimizer_bytes
    return {
        "architecture_version": config.architecture_version,
        "param_estimate": params,
        "active_params_per_token": active,
        "kv_bearing_layers": kv_layers,
        "recurrent_layers": linear_layers,
        "batch_size": batch_size,
        "seq_len": seq,
        "gradient_checkpointing": gradient_checkpointing,
        "bf16_weight_gb": _gib(weight_bytes),
        "bf16_gradient_gb": _gib(gradient_bytes),
        "adamw_optimizer_gb": _gib(optimizer_bytes),
        "training_state_gb": _gib(training_state_bytes),
        "activation_gb": _gib(activation_bytes),
        "total_training_gb": _gib(training_state_bytes + activation_bytes),
        "kv_cache_gb_per_1k_tokens": _gib(kv_per_token_bytes * 1000),
        "kv_cache_gb_at_context": _gib(kv_at_context_bytes),
        "recurrent_state_gb": _gib(recurrent_bytes),
        "total_inference_gb_at_context": _gib(
            weight_bytes + kv_at_context_bytes + recurrent_bytes + config.vocab_size * 4
        ),
    }


def tier_table() -> Dict[str, Dict[str, Any]]:
    """Estimate every declared tier spec (sizing only)."""
    return {name: estimate_tier(cfg) for name, cfg in SOREN_TIER_SPECS.items()}


def main() -> None:
    print("Soren sizing specs - analytical estimates only, no weights allocated, nothing trained")
    print(f"{'spec':20s} {'total':>10s} {'active':>10s} {'w_bf16':>9s} {'adamw':>9s} {'kv/1k':>8s} {'kv_ctx':>9s}")
    for name, cfg in SOREN_TIER_SPECS.items():
        est = estimate_tier(cfg)
        print(
            f"{name:20s} {est['param_estimate'] / 1e9:9.3f}B {est['active_params_per_token'] / 1e9:9.3f}B "
            f"{est['bf16_weight_gb']:8.2f}G {est['adamw_optimizer_gb']:8.2f}G "
            f"{est['kv_cache_gb_per_1k_tokens'] * 1024:7.1f}M {est['kv_cache_gb_at_context']:8.2f}G"
        )


if __name__ == "__main__":
    main()
