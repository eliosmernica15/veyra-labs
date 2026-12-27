#!/usr/bin/env python3
"""Pure capacity estimates for large-model serving (WP48).

Framework-free and deterministic: stdlib only, no I/O, no clocks, no
randomness. Every function takes plain dicts/numbers and returns plain
numbers/dicts, so the arithmetic can be unit-tested against hand-computed
values (``tests/unit/test_soren_capacity.py``).

Units
-----
* ``*_gb``  fields are **decimal** gigabytes (1 GB = 10**9 bytes), matching
  how parameter counts times bytes-per-parameter are usually quoted
  (e.g. 763B FP8 parameters ~= 763 GB of weights).
* ``*_gib`` fields are gibibytes (1 GiB = 1024**3 bytes), provided because
  GPU memory is often reported that way. The estimator sizes GPUs in GB;
  it reports GiB alongside so nobody has to convert by hand.

Model spec
----------
A spec is a plain dict::

    {
        "params_total": 763_000_000_000,   # required, > 0
        "params_active": 763_000_000_000,  # optional; defaults to params_total
        "quant_bytes_per_param": 1.0,      # required, 0 < x <= 8 (FP8 = 1.0)
        "context_length": 1_000_000,       # required, positive int
        "kv_bytes_per_token": 0,           # optional; defaults to 0 (see below)
    }

``kv_bytes_per_token`` is architecture-derived
(``2 * layers * kv_heads * head_dim * kv_element_bytes`` per token for a
standard KV cache). 0 means "KV cache not counted": the result is then a
**lower bound**, not a fit guarantee. Unknown keys are rejected so a typo
cannot silently drop a term.

Serving footprint
-----------------
``total = (weights + kv_cache_at_context * concurrent_sequences) * overhead``

``overhead_factor`` (default 1.20) covers activations, fragmentation,
runtime buffers and scaffolding above raw weights+KV. GPU counts use a
``usable_fraction`` (default 0.90) of each card's nominal memory, because
a card cannot be filled to 100% in practice.

GPU tiers and prices
--------------------
The tier table spans 24/48/80/96 GB cards. Prices are **planning
estimates as of 2026-12 and must be re-verified before any budget
approval**. The only fetched anchors baked in are the Hugging Face
list prices recorded for WP48: ``a100-large`` $2.50/hr (used for the
80 GB tier), ``t4-small`` $0.40/hr and ``cpu-basic`` $0/hr; storage was
quoted at roughly $8-12/TB/month (see ``storage_cost_usd_per_month``).
The 24/48/96 GB per-hour figures are round planning estimates, not
vendor quotes.

Recommended tier
----------------
CPU if the footprint fits the assumed CPU RAM; otherwise the smallest
tier that fits on a single GPU; otherwise the 80 GB tier with as many
GPUs as needed (the reference large-model tier). ``multi_node_required``
is true when that recommendation needs more than ``GPUS_PER_NODE`` (8)
GPUs. Many small cards are *not* treated as equivalent to fewer large
cards: the counts are reported per tier, but the cost recommendation
does not pick "43x24 GB" over an 80 GB multi-GPU node.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping

GB_BYTES = 10**9
GIB_BYTES = 1024**3

DEFAULT_OVERHEAD_FACTOR = 1.20
DEFAULT_USABLE_FRACTION = 0.90
DEFAULT_CPU_RAM_GB = 16.0
GPUS_PER_NODE = 8

PRICE_TABLE_AS_OF = "2026-12 (planning estimates; re-verify before budget approval)"

# Fetched Hugging Face anchors recorded for WP48 (USD). Only the
# a100-large anchor is wired into a GPU tier; the others are kept here so
# docs/tests cite one source of truth instead of copying numbers around.
HF_PRICE_ANCHORS_USD_PER_HOUR: Dict[str, float] = {
    "cpu-basic": 0.0,
    "t4-small": 0.40,
    "a100-large": 2.50,
}
HF_STORAGE_USD_PER_TB_MONTH = (8.0, 12.0)


@dataclass(frozen=True)
class GpuTier:
    """One GPU memory tier and its estimated per-GPU hourly price."""

    name: str
    memory_gb: float
    hourly_usd_per_gpu: float
    price_basis: str


GPU_TIERS: tuple[GpuTier, ...] = (
    GpuTier("gpu-24gb", 24.0, 0.60, "planning estimate 2026-12; re-verify"),
    GpuTier("gpu-48gb", 48.0, 1.25, "planning estimate 2026-12; re-verify"),
    GpuTier(
        "gpu-80gb",
        80.0,
        HF_PRICE_ANCHORS_USD_PER_HOUR["a100-large"],
        "HF a100-large anchor $2.50/hr (fetched 2026-12)",
    ),
    GpuTier("gpu-96gb", 96.0, 3.00, "planning estimate 2026-12; re-verify"),
)

REFERENCE_LARGE_TIER = "gpu-80gb"

_ALLOWED_KEYS = frozenset(
    {
        "params_total",
        "params_active",
        "quant_bytes_per_param",
        "context_length",
        "kv_bytes_per_token",
    }
)
_REQUIRED_KEYS = ("params_total", "quant_bytes_per_param", "context_length")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_number(spec: Mapping[str, Any], key: str) -> float:
    value = spec[key]
    if not _is_number(value) or not math.isfinite(float(value)):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    if float(value) <= 0:
        raise ValueError(f"{key} must be > 0, got {value!r}")
    return float(value)


def validate_model_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate a model spec dict and return a normalized copy.

    Fills ``params_active`` with ``params_total`` (dense assumption) and
    ``kv_bytes_per_token`` with 0 when omitted. Raises ``ValueError`` for
    any missing/invalid field or unknown key; raises ``TypeError`` when
    ``spec`` is not a mapping.
    """
    if not isinstance(spec, Mapping):
        raise TypeError(f"model spec must be a mapping, got {type(spec).__name__}")
    unknown = sorted(set(spec) - _ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"unknown model spec keys: {unknown}")
    for key in _REQUIRED_KEYS:
        if key not in spec:
            raise ValueError(f"model spec is missing required key: {key}")

    params_total = _positive_number(spec, "params_total")
    quant = _positive_number(spec, "quant_bytes_per_param")
    if quant > 8.0:
        raise ValueError(f"quant_bytes_per_param must be <= 8 (fp64), got {quant!r}")

    context = spec["context_length"]
    if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
        raise ValueError(f"context_length must be a positive int, got {context!r}")

    if "params_active" in spec:
        params_active = _positive_number(spec, "params_active")
    else:
        params_active = params_total
    if params_active > params_total:
        raise ValueError(
            f"params_active ({params_active!r}) must be <= params_total ({params_total!r})"
        )

    if "kv_bytes_per_token" in spec:
        kv_raw = spec["kv_bytes_per_token"]
        if not _is_number(kv_raw) or not math.isfinite(float(kv_raw)):
            raise ValueError(f"kv_bytes_per_token must be a finite number, got {kv_raw!r}")
        if float(kv_raw) < 0:
            raise ValueError(f"kv_bytes_per_token must be >= 0, got {kv_raw!r}")
        kv_bytes = float(kv_raw)
    else:
        kv_bytes = 0.0

    return {
        "params_total": params_total,
        "params_active": params_active,
        "quant_bytes_per_param": quant,
        "context_length": context,
        "kv_bytes_per_token": kv_bytes,
    }


def _validate_overhead(overhead_factor: float) -> float:
    if not _is_number(overhead_factor) or not math.isfinite(float(overhead_factor)):
        raise ValueError(f"overhead_factor must be a finite number, got {overhead_factor!r}")
    if float(overhead_factor) < 1.0:
        raise ValueError(f"overhead_factor must be >= 1.0, got {overhead_factor!r}")
    return float(overhead_factor)


def _validate_concurrent(concurrent_sequences: int) -> int:
    if (
        isinstance(concurrent_sequences, bool)
        or not isinstance(concurrent_sequences, int)
        or concurrent_sequences <= 0
    ):
        raise ValueError(
            f"concurrent_sequences must be a positive int, got {concurrent_sequences!r}"
        )
    return concurrent_sequences


def _validate_usable_fraction(usable_fraction: float) -> float:
    if not _is_number(usable_fraction) or not math.isfinite(float(usable_fraction)):
        raise ValueError(f"usable_fraction must be a finite number, got {usable_fraction!r}")
    if not 0.0 < float(usable_fraction) <= 1.0:
        raise ValueError(f"usable_fraction must be in (0, 1], got {usable_fraction!r}")
    return float(usable_fraction)


def weights_gb(spec: Mapping[str, Any]) -> float:
    """Stored weight footprint in decimal GB for a model spec."""
    normalized = validate_model_spec(spec)
    return normalized["params_total"] * normalized["quant_bytes_per_param"] / GB_BYTES


def kv_cache_gb(spec: Mapping[str, Any], concurrent_sequences: int = 1) -> float:
    """KV cache (decimal GB) for all sequences at full context length."""
    normalized = validate_model_spec(spec)
    sequences = _validate_concurrent(concurrent_sequences)
    return (
        normalized["kv_bytes_per_token"]
        * normalized["context_length"]
        * sequences
        / GB_BYTES
    )


def total_vram_gb(
    spec: Mapping[str, Any],
    *,
    overhead_factor: float = DEFAULT_OVERHEAD_FACTOR,
    concurrent_sequences: int = 1,
) -> float:
    """Total serving footprint in decimal GB: (weights + KV) * overhead."""
    normalized = validate_model_spec(spec)
    overhead = _validate_overhead(overhead_factor)
    sequences = _validate_concurrent(concurrent_sequences)
    weights = normalized["params_total"] * normalized["quant_bytes_per_param"] / GB_BYTES
    kv = normalized["kv_bytes_per_token"] * normalized["context_length"] * sequences / GB_BYTES
    return (weights + kv) * overhead


def minimum_gpu_count(
    total_gb: float,
    gpu_memory_gb: float,
    *,
    usable_fraction: float = DEFAULT_USABLE_FRACTION,
) -> int:
    """GPUs of ``gpu_memory_gb`` needed for ``total_gb`` at ``usable_fraction``."""
    if not _is_number(total_gb) or not math.isfinite(float(total_gb)) or float(total_gb) <= 0:
        raise ValueError(f"total_gb must be a finite number > 0, got {total_gb!r}")
    if (
        not _is_number(gpu_memory_gb)
        or not math.isfinite(float(gpu_memory_gb))
        or float(gpu_memory_gb) <= 0
    ):
        raise ValueError(f"gpu_memory_gb must be a finite number > 0, got {gpu_memory_gb!r}")
    usable = _validate_usable_fraction(usable_fraction)
    capacity = float(gpu_memory_gb) * usable
    return max(1, math.ceil(float(total_gb) / capacity))


def storage_cost_usd_per_month(weights_gb_value: float) -> Dict[str, float]:
    """Estimated storage range (USD/month) at the WP48 HF anchor rates."""
    if (
        not _is_number(weights_gb_value)
        or not math.isfinite(float(weights_gb_value))
        or float(weights_gb_value) < 0
    ):
        raise ValueError(
            f"weights_gb must be a finite number >= 0, got {weights_gb_value!r}"
        )
    tb = float(weights_gb_value) / 1000.0
    low_rate, high_rate = HF_STORAGE_USD_PER_TB_MONTH
    return {
        "low_usd_per_month": tb * low_rate,
        "high_usd_per_month": tb * high_rate,
        "usd_per_tb_month_low": low_rate,
        "usd_per_tb_month_high": high_rate,
    }


def estimate_footprint(
    spec: Mapping[str, Any],
    *,
    overhead_factor: float = DEFAULT_OVERHEAD_FACTOR,
    concurrent_sequences: int = 1,
    cpu_ram_gb: float = DEFAULT_CPU_RAM_GB,
    usable_fraction: float = DEFAULT_USABLE_FRACTION,
) -> Dict[str, Any]:
    """Full footprint/cost estimate for a model spec. Pure and deterministic."""
    normalized = validate_model_spec(spec)
    overhead = _validate_overhead(overhead_factor)
    sequences = _validate_concurrent(concurrent_sequences)
    usable = _validate_usable_fraction(usable_fraction)
    if not _is_number(cpu_ram_gb) or not math.isfinite(float(cpu_ram_gb)) or float(cpu_ram_gb) <= 0:
        raise ValueError(f"cpu_ram_gb must be a finite number > 0, got {cpu_ram_gb!r}")

    weights = normalized["params_total"] * normalized["quant_bytes_per_param"] / GB_BYTES
    active_weights = (
        normalized["params_active"] * normalized["quant_bytes_per_param"] / GB_BYTES
    )
    kv_per_sequence = (
        normalized["kv_bytes_per_token"] * normalized["context_length"] / GB_BYTES
    )
    kv_total = kv_per_sequence * sequences
    subtotal = weights + kv_total
    total = subtotal * overhead

    gpu_counts: Dict[str, int] = {}
    hourly_by_tier: Dict[str, float] = {}
    for tier in GPU_TIERS:
        count = minimum_gpu_count(total, tier.memory_gb, usable_fraction=usable)
        gpu_counts[tier.name] = count
        hourly_by_tier[tier.name] = count * tier.hourly_usd_per_gpu

    fits_cpu = total <= float(cpu_ram_gb)

    notes = []
    if normalized["kv_bytes_per_token"] == 0:
        notes.append(
            "kv_bytes_per_token is 0/unknown: KV cache counted as 0, "
            "so this footprint is a lower bound only"
        )
    if "params_active" not in spec:
        notes.append(
            "params_active omitted: assumed equal to params_total (dense upper bound)"
        )

    if fits_cpu:
        recommended_tier = "cpu"
        recommended_count = 0
        recommended_memory = 0.0
        recommended_hourly = 0.0
    else:
        single = next(
            (t for t in GPU_TIERS if gpu_counts[t.name] == 1), None
        )
        if single is not None:
            recommended_tier = single.name
            recommended_count = 1
            recommended_memory = single.memory_gb
            recommended_hourly = single.hourly_usd_per_gpu
        else:
            reference = next(t for t in GPU_TIERS if t.name == REFERENCE_LARGE_TIER)
            recommended_tier = reference.name
            recommended_count = gpu_counts[reference.name]
            recommended_memory = reference.memory_gb
            recommended_hourly = hourly_by_tier[reference.name]

    recommended_nodes = (
        math.ceil(recommended_count / GPUS_PER_NODE) if recommended_count else 0
    )

    return {
        "params_total": normalized["params_total"],
        "params_active": normalized["params_active"],
        "quant_bytes_per_param": normalized["quant_bytes_per_param"],
        "context_length": normalized["context_length"],
        "kv_bytes_per_token": normalized["kv_bytes_per_token"],
        "weights_gb": weights,
        "weights_gib": weights * GB_BYTES / GIB_BYTES,
        "active_weights_gb": active_weights,
        "kv_cache_gb_per_sequence_at_context": kv_per_sequence,
        "kv_cache_gb_at_context": kv_total,
        "concurrent_sequences": sequences,
        "subtotal_gb": subtotal,
        "overhead_factor": overhead,
        "total_vram_gb": total,
        "total_vram_gib": total * GB_BYTES / GIB_BYTES,
        "usable_fraction": usable,
        "cpu_ram_gb": float(cpu_ram_gb),
        "fits_cpu": fits_cpu,
        "requires_gpu": not fits_cpu,
        "gpu_counts": gpu_counts,
        "hourly_usd_by_tier": hourly_by_tier,
        "recommended_tier": recommended_tier,
        "recommended_gpu_count": recommended_count,
        "recommended_gpu_memory_gb": recommended_memory,
        "recommended_nodes": recommended_nodes,
        "multi_node_required": recommended_count > GPUS_PER_NODE,
        "estimated_hourly_usd": recommended_hourly,
        "estimated_monthly_usd_730h": recommended_hourly * 730.0,
        "storage_cost_usd_per_month": storage_cost_usd_per_month(weights),
        "gpu_tiers": [
            {
                "name": tier.name,
                "memory_gb": tier.memory_gb,
                "hourly_usd_per_gpu": tier.hourly_usd_per_gpu,
                "price_basis": tier.price_basis,
            }
            for tier in GPU_TIERS
        ],
        "price_table_as_of": PRICE_TABLE_AS_OF,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Reference specs used by docs/tests (values only; no weights are loaded)
# ---------------------------------------------------------------------------

# Soren-125M (ml/models/soren.py): 124,278,528 params, fp32 inference,
# 2048 context. kv_bytes_per_token = 2 * 12 layers * 4 kv_heads *
# 64 head_dim * 4 bytes (fp32) = 24,576.
SOREN_125M_FP32_SPEC: Dict[str, Any] = {
    "params_total": 124_278_528,
    "params_active": 121_917_696,
    "quant_bytes_per_param": 4.0,
    "context_length": 2_048,
    "kv_bytes_per_token": 24_576,
}

# DeepSeek-V4.1-Flash class (WP48 context): 763B total params, FP8
# (1 byte/param), ~1M context. params_active and kv_bytes_per_token are
# not asserted here: active defaults to params_total (dense upper bound)
# and KV defaults to 0, so the DeepSeek estimate is a weights-only lower
# bound from the estimator. 763B FP8 weights alone already exceed
# 8 x 80 GB cards once overhead is applied.
DEEPSEEK_V41_FLASH_FP8_SPEC: Dict[str, Any] = {
    "params_total": 763_000_000_000,
    "quant_bytes_per_param": 1.0,
    "context_length": 1_000_000,
}


__all__ = [
    "DEEPSEEK_V41_FLASH_FP8_SPEC",
    "DEFAULT_CPU_RAM_GB",
    "DEFAULT_OVERHEAD_FACTOR",
    "DEFAULT_USABLE_FRACTION",
    "GB_BYTES",
    "GIB_BYTES",
    "GPU_TIERS",
    "GPUS_PER_NODE",
    "GpuTier",
    "HF_PRICE_ANCHORS_USD_PER_HOUR",
    "HF_STORAGE_USD_PER_TB_MONTH",
    "PRICE_TABLE_AS_OF",
    "REFERENCE_LARGE_TIER",
    "SOREN_125M_FP32_SPEC",
    "estimate_footprint",
    "kv_cache_gb",
    "minimum_gpu_count",
    "storage_cost_usd_per_month",
    "total_vram_gb",
    "validate_model_spec",
    "weights_gb",
]
