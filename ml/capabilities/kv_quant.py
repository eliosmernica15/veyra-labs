"""KV-cache quantization planning helpers for long-context inference."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class KVQuantPlan:
    bits: int
    group_size: int
    estimated_bytes: int
    savings_ratio: float
    notes: str


def estimate_kv_bytes(
    *,
    layers: int,
    heads: int,
    head_dim: int,
    seq_len: int,
    batch: int = 1,
    bytes_per_elem: int = 2,
) -> int:
    # K + V per layer
    return layers * 2 * batch * heads * seq_len * head_dim * bytes_per_elem


def plan_kv_quant(
    *,
    layers: int,
    heads: int,
    head_dim: int,
    seq_len: int,
    batch: int = 1,
    bits: int = 8,
    group_size: int = 64,
) -> KVQuantPlan:
    fp16 = estimate_kv_bytes(
        layers=layers, heads=heads, head_dim=head_dim, seq_len=seq_len, batch=batch, bytes_per_elem=2
    )
    # quantized + scales (approx): elements * bits/8 + scales per group
    elems = layers * 2 * batch * heads * seq_len * head_dim
    quant = (elems * bits) // 8
    groups = (elems + group_size - 1) // group_size
    scales = groups * 2  # fp16 scales
    total = quant + scales
    savings = 1.0 - (total / max(1, fp16))
    return KVQuantPlan(
        bits=bits,
        group_size=group_size,
        estimated_bytes=total,
        savings_ratio=round(max(0.0, savings), 3),
        notes="Protocol estimate; wire into runtime cache allocator when CUDA path lands.",
    )


def should_quantize(*, seq_len: int, vram_budget_mb: int, fp16_kv_mb: float) -> bool:
    if seq_len >= 4096 and fp16_kv_mb > vram_budget_mb * 0.35:
        return True
    return fp16_kv_mb > vram_budget_mb * 0.55
