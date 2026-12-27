#!/usr/bin/env python3
"""Tests for the WP48 serving-capacity estimator (pure arithmetic only).

All expected values below are hand-computed from the documented formulas:
weights_gb = params_total * quant_bytes_per_param / 1e9,
kv_gb = kv_bytes_per_token * context_length * sequences / 1e9,
total = (weights + kv) * overhead (default 1.20),
gpu_count = ceil(total / (tier_memory_gb * usable_fraction)) (default 0.90).
"""
from __future__ import annotations

import copy
import math

import pytest

from ml.serving.capacity import (
    DEEPSEEK_V41_FLASH_FP8_SPEC,
    GPUS_PER_NODE,
    SOREN_125M_FP32_SPEC,
    estimate_footprint,
    kv_cache_gb,
    minimum_gpu_count,
    storage_cost_usd_per_month,
    total_vram_gb,
    validate_model_spec,
    weights_gb,
)

# Hand-computed reference spec:
# weights = 10e9 * 2 / 1e9 = 20.0 GB; kv = 1e6 * 1000 / 1e9 = 1.0 GB;
# total = (20 + 1) * 1.2 = 25.2 GB.
HAND_SPEC = {
    "params_total": 10_000_000_000,
    "params_active": 10_000_000_000,
    "quant_bytes_per_param": 2.0,
    "context_length": 1_000,
    "kv_bytes_per_token": 1_000_000,
}


def test_hand_computed_footprint_exact() -> None:
    assert weights_gb(HAND_SPEC) == 20.0
    assert kv_cache_gb(HAND_SPEC) == 1.0
    assert total_vram_gb(HAND_SPEC) == pytest.approx(25.2)

    est = estimate_footprint(HAND_SPEC)
    assert est["weights_gb"] == 20.0
    assert est["weights_gib"] == pytest.approx(20_000_000_000 / 1024**3)
    assert est["kv_cache_gb_per_sequence_at_context"] == 1.0
    assert est["kv_cache_gb_at_context"] == 1.0
    assert est["subtotal_gb"] == 21.0
    assert est["total_vram_gb"] == pytest.approx(25.2)
    assert est["total_vram_gib"] == pytest.approx(25.2 * 10**9 / 1024**3)


def test_hand_spec_tier_counts_and_recommendation() -> None:
    est = estimate_footprint(HAND_SPEC)
    # 25.2 GB: 24*0.9=21.6 -> 2; 48*0.9=43.2 -> 1; 80/96 -> 1.
    assert est["gpu_counts"] == {
        "gpu-24gb": 2,
        "gpu-48gb": 1,
        "gpu-80gb": 1,
        "gpu-96gb": 1,
    }
    # Smallest tier fitting on one GPU is 48 GB at the $1.25/hr estimate.
    assert est["recommended_tier"] == "gpu-48gb"
    assert est["recommended_gpu_count"] == 1
    assert est["estimated_hourly_usd"] == 1.25
    assert est["hourly_usd_by_tier"]["gpu-80gb"] == 2.50
    assert est["fits_cpu"] is False
    assert est["multi_node_required"] is False


def test_concurrent_sequences_scale_kv_only() -> None:
    est = estimate_footprint(HAND_SPEC, concurrent_sequences=4)
    assert est["kv_cache_gb_at_context"] == 4.0
    # (20 + 4) * 1.2 = 28.8
    assert est["total_vram_gb"] == pytest.approx(28.8)
    assert kv_cache_gb(HAND_SPEC, concurrent_sequences=4) == 4.0


def test_overhead_factor_is_applied_and_validated() -> None:
    assert total_vram_gb(HAND_SPEC, overhead_factor=1.0) == pytest.approx(21.0)
    with pytest.raises(ValueError):
        total_vram_gb(HAND_SPEC, overhead_factor=0.9)
    with pytest.raises(ValueError):
        estimate_footprint(HAND_SPEC, concurrent_sequences=0)


def test_tier_boundary_exact_fit_is_one_gpu() -> None:
    # 18e9 params * 1 byte = 18 GB weights; *1.2 overhead = 21.6 GB total,
    # exactly the usable capacity of a 24 GB card (24 * 0.90). Must be 1, not 2.
    spec = {
        "params_total": 18_000_000_000,
        "params_active": 18_000_000_000,
        "quant_bytes_per_param": 1.0,
        "context_length": 1_000,
        "kv_bytes_per_token": 0,
    }
    est = estimate_footprint(spec)
    assert est["total_vram_gb"] == pytest.approx(21.6)
    assert est["gpu_counts"]["gpu-24gb"] == 1
    assert est["recommended_tier"] == "gpu-24gb"

    # Just over the boundary needs a second 24 GB card but still fits 48 GB.
    over = dict(spec, params_total=18_100_000_000, params_active=18_100_000_000)
    est_over = estimate_footprint(over)
    assert est_over["total_vram_gb"] == pytest.approx(21.72)
    assert est_over["gpu_counts"]["gpu-24gb"] == 2
    assert est_over["gpu_counts"]["gpu-48gb"] == 1


def test_minimum_gpu_count_boundaries() -> None:
    assert minimum_gpu_count(21.6, 24.0) == 1
    assert minimum_gpu_count(21.6 + 1e-9, 24.0) == 2
    assert minimum_gpu_count(72.0, 80.0) == 1
    assert minimum_gpu_count(72.0 + 0.1, 80.0) == 2
    assert minimum_gpu_count(10.0, 80.0, usable_fraction=1.0) == 1
    with pytest.raises(ValueError):
        minimum_gpu_count(0.0, 80.0)
    with pytest.raises(ValueError):
        minimum_gpu_count(10.0, 0.0)
    with pytest.raises(ValueError):
        minimum_gpu_count(10.0, 80.0, usable_fraction=0.0)
    with pytest.raises(ValueError):
        minimum_gpu_count(10.0, 80.0, usable_fraction=1.1)


def test_deepseek_v41_flash_spec_is_multi_node() -> None:
    est = estimate_footprint(DEEPSEEK_V41_FLASH_FP8_SPEC)
    # 763B params * 1 byte = 763.0 GB weights (lower bound: KV counted as 0).
    assert est["weights_gb"] == 763.0
    assert est["kv_cache_gb_at_context"] == 0.0
    assert est["total_vram_gb"] == pytest.approx(763.0 * 1.20)
    # 915.6 / (80 * 0.9) = 12.72 -> 13 GPUs; more than 8 per node.
    assert est["gpu_counts"]["gpu-80gb"] == 13
    assert est["gpu_counts"]["gpu-80gb"] >= 8
    assert est["recommended_tier"] == "gpu-80gb"
    assert est["recommended_gpu_count"] == 13
    assert est["multi_node_required"] is True
    assert GPUS_PER_NODE == 8
    assert est["recommended_nodes"] == 2
    assert est["estimated_hourly_usd"] == pytest.approx(13 * 2.50)
    assert any("lower bound" in note for note in est["notes"])
    # Weight storage at the $8-12/TB/mo anchors: 0.763 TB.
    assert est["storage_cost_usd_per_month"]["low_usd_per_month"] == pytest.approx(0.763 * 8)
    assert est["storage_cost_usd_per_month"]["high_usd_per_month"] == pytest.approx(0.763 * 12)


def test_soren_125m_fp32_fits_cpu() -> None:
    est = estimate_footprint(SOREN_125M_FP32_SPEC)
    # 124,278,528 * 4 bytes = 497,114,112 bytes = 0.497114112 GB.
    assert est["weights_gb"] == pytest.approx(0.497114112)
    # KV: 24,576 bytes/token * 2048 tokens = 50,331,648 bytes = 0.050331648 GB.
    assert est["kv_cache_gb_at_context"] == pytest.approx(0.050331648)
    assert est["total_vram_gb"] == pytest.approx((0.497114112 + 0.050331648) * 1.20)
    assert est["total_vram_gb"] < 1.0
    assert est["fits_cpu"] is True
    assert est["requires_gpu"] is False
    assert est["recommended_tier"] == "cpu"
    assert est["recommended_gpu_count"] == 0
    assert est["estimated_hourly_usd"] == 0.0
    assert est["multi_node_required"] is False


def test_simple_0p4gb_cpu_spec() -> None:
    # 100M params fp32 = exactly 0.4 GB of weights (task headline example).
    spec = {
        "params_total": 100_000_000,
        "params_active": 100_000_000,
        "quant_bytes_per_param": 4.0,
        "context_length": 512,
        "kv_bytes_per_token": 10_000,
    }
    est = estimate_footprint(spec)
    assert est["weights_gb"] == pytest.approx(0.4)
    assert est["fits_cpu"] is True


def test_validate_defaults_and_does_not_mutate_input() -> None:
    spec = {"params_total": 100, "quant_bytes_per_param": 2.0, "context_length": 10}
    snapshot = copy.deepcopy(spec)
    normalized = validate_model_spec(spec)
    assert spec == snapshot
    assert normalized["params_active"] == 100.0
    assert normalized["kv_bytes_per_token"] == 0.0


@pytest.mark.parametrize(
    "bad_spec",
    [
        {},
        {"quant_bytes_per_param": 1.0, "context_length": 10},
        {"params_total": 100, "context_length": 10},
        {"params_total": 100, "quant_bytes_per_param": 1.0},
        {"params_total": 0, "quant_bytes_per_param": 1.0, "context_length": 10},
        {"params_total": -5, "quant_bytes_per_param": 1.0, "context_length": 10},
        {"params_total": 100, "quant_bytes_per_param": 0, "context_length": 10},
        {"params_total": 100, "quant_bytes_per_param": 9.0, "context_length": 10},
        {"params_total": 100, "quant_bytes_per_param": 1.0, "context_length": 0},
        {"params_total": 100, "quant_bytes_per_param": 1.0, "context_length": -1},
        {"params_total": 100, "quant_bytes_per_param": 1.0, "context_length": 10.5},
        {
            "params_total": 100,
            "params_active": 101,
            "quant_bytes_per_param": 1.0,
            "context_length": 10,
        },
        {
            "params_total": 100,
            "params_active": 0,
            "quant_bytes_per_param": 1.0,
            "context_length": 10,
        },
        {
            "params_total": 100,
            "quant_bytes_per_param": 1.0,
            "context_length": 10,
            "kv_bytes_per_token": -1,
        },
        {
            "params_total": 100,
            "quant_bytes_per_param": 1.0,
            "context_length": 10,
            "typo_key": 1,
        },
        {"params_total": float("nan"), "quant_bytes_per_param": 1.0, "context_length": 10},
        {"params_total": float("inf"), "quant_bytes_per_param": 1.0, "context_length": 10},
        {"params_total": True, "quant_bytes_per_param": 1.0, "context_length": 10},
        {"params_total": "100", "quant_bytes_per_param": 1.0, "context_length": 10},
    ],
)
def test_invalid_specs_are_refused(bad_spec) -> None:
    with pytest.raises(ValueError):
        validate_model_spec(bad_spec)
    with pytest.raises(ValueError):
        estimate_footprint(bad_spec)


def test_non_mapping_spec_refused() -> None:
    with pytest.raises(TypeError):
        validate_model_spec([("params_total", 100)])  # type: ignore[arg-type]


def test_storage_cost_helper() -> None:
    cost = storage_cost_usd_per_month(1000.0)
    assert cost["low_usd_per_month"] == 8.0
    assert cost["high_usd_per_month"] == 12.0
    assert storage_cost_usd_per_month(0.0)["low_usd_per_month"] == 0.0
    with pytest.raises(ValueError):
        storage_cost_usd_per_month(-1.0)


def test_estimator_is_deterministic_and_json_scalar_clean() -> None:
    first = estimate_footprint(HAND_SPEC)
    second = estimate_footprint(dict(HAND_SPEC))
    assert first == second
    for value in first.values():
        assert not (isinstance(value, float) and math.isnan(value))
