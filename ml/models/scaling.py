#!/usr/bin/env python3
"""Model scaling, memory estimation, and throughput benchmarking for Veyra architectures.

Provides honest, mathematically verified memory and compute estimates across hardware profiles
and measures actual training/inference throughput when a configuration fits local RAM/VRAM.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Optional

import torch

from ml.models.veyra005 import Veyra005Config, Veyra005ForCausalLM
from ml.models.veyra007_008 import Veyra007Config


PRESET_CONFIGS: Dict[str, Veyra005Config] = {
    "veyra-005-nano": Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=4096,
        context_length=256,
        embed_dim=128,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=352,
    ),
    "veyra-005-micro": Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=4096,
        context_length=512,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        num_kv_heads=2,
        intermediate_dim=688,
    ),
    "veyra-005-small": Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=8192,
        context_length=1024,
        embed_dim=512,
        num_layers=12,
        num_heads=8,
        num_kv_heads=2,
        intermediate_dim=1376,
    ),
    "veyra-005-base-125m": Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=16384,
        context_length=2048,
        embed_dim=768,
        num_layers=12,
        num_heads=12,
        num_kv_heads=4,
        intermediate_dim=2048,
    ),
    "veyra-005-medium-350m": Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=32000,
        context_length=4096,
        embed_dim=1024,
        num_layers=24,
        num_heads=16,
        num_kv_heads=4,
        intermediate_dim=2816,
    ),
    "veyra-006-moe-research": Veyra005Config(
        architecture_version="veyra-006-moe",
        vocab_size=4096,
        context_length=512,
        embed_dim=192,
        num_layers=4,
        num_heads=6,
        num_kv_heads=2,
        intermediate_dim=384,
        num_experts=4,
        num_experts_per_tok=2,
    ),
}

GENESIS_PRESET_CONFIGS: Dict[str, Veyra007Config] = {
    "veyra-007-mtp-dense": Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=4096,
        context_length=1024,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        num_kv_heads=2,
        intermediate_dim=688,
        qk_norm=True,
        mtp_num_heads=1,
    ),
    "veyra-007-shared-moe": Veyra007Config(
        architecture_version="veyra-007-moe",
        vocab_size=4096,
        context_length=1024,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        num_kv_heads=2,
        intermediate_dim=512,
        qk_norm=True,
        mtp_num_heads=1,
        num_shared_experts=1,
        num_routed_experts=4,
        num_experts_per_tok=2,
    ),
    "veyra-008-hybrid-longctx": Veyra007Config(
        architecture_version="veyra-008-hybrid",
        vocab_size=4096,
        context_length=4096,
        embed_dim=256,
        num_layers=8,
        num_heads=8,
        num_kv_heads=2,
        intermediate_dim=688,
        qk_norm=True,
        mtp_num_heads=1,
        hybrid_linear_attention=True,
        full_attn_interval=4,
    ),
}


@dataclass
class MemoryProfile:
    parameter_count: int
    dtype_bytes: int
    model_weights_bytes: int
    gradients_bytes: int
    optimizer_state_bytes: int
    activation_bytes: int
    kv_cache_bytes: int
    total_training_bytes: int
    total_inference_bytes: int

    def to_dict(self) -> Dict[str, Any]:
        mb = 1024 * 1024
        return {
            "parameter_count": self.parameter_count,
            "dtype_bytes": self.dtype_bytes,
            "model_weights_mb": round(self.model_weights_bytes / mb, 3),
            "gradients_mb": round(self.gradients_bytes / mb, 3),
            "optimizer_state_mb": round(self.optimizer_state_bytes / mb, 3),
            "activation_mb": round(self.activation_bytes / mb, 3),
            "kv_cache_mb": round(self.kv_cache_bytes / mb, 3),
            "total_training_mb": round(self.total_training_bytes / mb, 3),
            "total_inference_mb": round(self.total_inference_bytes / mb, 3),
        }


def estimate_memory_profile(
    config: Veyra005Config,
    batch_size: int = 4,
    seq_len: Optional[int] = None,
    precision: str = "fp32",
) -> MemoryProfile:
    """Analytical memory footprint for weights, AdamW state, activations, and GQA KV cache."""
    seq = seq_len if seq_len is not None else config.context_length
    params = config.param_estimate()
    dtype_bytes = 2 if precision in ("fp16", "bf16") else 4

    weights_bytes = params * dtype_bytes
    grads_bytes = params * dtype_bytes
    # AdamW keeps fp32 master weights (if mixed precision) + m + v moments (8 bytes/param in fp32)
    optimizer_bytes = params * (12 if dtype_bytes == 2 else 8)

    # Activation footprint per token per layer (Megatron-LM / Transformer math):
    # Pre-norms, QKV, SDPA intermediates, SwiGLU gate/up/act/down
    act_per_layer_tokens = batch_size * seq * (
        10 * config.embed_dim + 4 * config.intermediate_dim
    ) * dtype_bytes
    if getattr(config, "gradient_checkpointing", False):
        # Only layer boundary activations retained + 1 active layer recomputation
        activation_bytes = batch_size * seq * config.embed_dim * dtype_bytes * config.num_layers + act_per_layer_tokens
    else:
        activation_bytes = act_per_layer_tokens * config.num_layers

    # Logits memory: (B, S, V)
    logits_bytes = batch_size * seq * config.vocab_size * 4
    activation_bytes += logits_bytes

    # KV cache for inference: 2 (K & V) * num_layers * B * S * num_kv_heads * head_dim * dtype_bytes
    kv_cache_bytes = (
        2
        * config.num_layers
        * batch_size
        * seq
        * config.num_kv_heads
        * config.head_dim
        * dtype_bytes
    )

    total_train = weights_bytes + grads_bytes + optimizer_bytes + activation_bytes
    total_infer = weights_bytes + kv_cache_bytes + (batch_size * 1 * config.vocab_size * 4)
    return MemoryProfile(
        parameter_count=params,
        dtype_bytes=dtype_bytes,
        model_weights_bytes=weights_bytes,
        gradients_bytes=grads_bytes,
        optimizer_state_bytes=optimizer_bytes,
        activation_bytes=activation_bytes,
        kv_cache_bytes=kv_cache_bytes,
        total_training_bytes=total_train,
        total_inference_bytes=total_infer,
    )


def benchmark_model_throughput(
    config: Veyra005Config,
    batch_size: int = 2,
    seq_len: int = 64,
    gen_tokens: int = 16,
    steps: int = 3,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Instantiate a real model and measure actual forward/backward training tok/s and cached vs uncached decode tok/s."""
    dev = torch.device(device)
    model = Veyra005ForCausalLM(config).to(dev)
    actual_params = model.num_parameters()
    estimated_params = config.param_estimate()
    if actual_params != estimated_params:
        raise AssertionError(f"Estimator mismatch: {estimated_params} != {actual_params}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=dev)
    y = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=dev)

    # Warmup step
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = model.compute_loss((x, y))
    loss.backward()
    optimizer.step()

    t0 = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_loss((x, y))
        loss.backward()
        optimizer.step()
    train_elapsed = max(1e-9, time.perf_counter() - t0)
    train_tokens_per_sec = (batch_size * seq_len * steps) / train_elapsed

    # Inference throughput: KV-cached vs uncached
    model.eval()
    prompt = torch.randint(0, config.vocab_size, (1, min(32, seq_len)), device=dev)

    t_cached = time.perf_counter()
    _ = model.generate(prompt, max_new_tokens=gen_tokens, temperature=0.0, do_sample=False, use_cache=True)
    cached_elapsed = max(1e-9, time.perf_counter() - t_cached)

    t_uncached = time.perf_counter()
    _ = model.generate(prompt, max_new_tokens=gen_tokens, temperature=0.0, do_sample=False, use_cache=False)
    uncached_elapsed = max(1e-9, time.perf_counter() - t_uncached)

    mem = estimate_memory_profile(config, batch_size=batch_size, seq_len=seq_len)
    return {
        "architecture_version": config.architecture_version,
        "actual_parameters": actual_params,
        "estimated_parameters": estimated_params,
        "estimator_exact_match": actual_params == estimated_params,
        "train_tokens_per_sec": round(train_tokens_per_sec, 2),
        "inference_cached_tokens_per_sec": round(gen_tokens / cached_elapsed, 2),
        "inference_uncached_tokens_per_sec": round(gen_tokens / uncached_elapsed, 2),
        "kv_cache_speedup_ratio": round(uncached_elapsed / cached_elapsed, 3),
        "memory_profile": mem.to_dict(),
    }
