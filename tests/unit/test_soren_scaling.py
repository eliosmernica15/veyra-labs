#!/usr/bin/env python3
"""Tests for Soren scaling-tier estimates (sizing only, never allocate 3B weights)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

import ml.models.veyra007_008 as veyra007_008
from ml.models.soren import SOREN_3B_CONFIG, build_soren_125m
from ml.models.soren_scale import (
    SOREN_3B_HYBRID_CONFIG,
    SOREN_TIER_SPECS,
    estimate_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GIB = 1024 ** 3


@pytest.fixture(scope="module")
def soren_125m_config():
    _model, config = build_soren_125m()
    return config


def test_125m_estimate_exact(soren_125m_config) -> None:
    est = estimate_tier(soren_125m_config)
    assert est["param_estimate"] == 124_278_528
    assert est["active_params_per_token"] == 121_917_696
    assert est["bf16_weight_gb"] == pytest.approx(124_278_528 * 2 / GIB)
    assert est["adamw_optimizer_gb"] == pytest.approx(124_278_528 * 12 / GIB)
    assert est["kv_bearing_layers"] == soren_125m_config.num_layers
    assert est["recurrent_state_gb"] == 0.0


def test_3b_dense_estimate_exact() -> None:
    est = estimate_tier(SOREN_3B_CONFIG)
    assert est["param_estimate"] == 3_003_336_704
    assert est["active_params_per_token"] == 2_986_555_392
    assert est["bf16_weight_gb"] == pytest.approx(3_003_336_704 * 2 / GIB)
    assert est["adamw_optimizer_gb"] == pytest.approx(3_003_336_704 * 12 / GIB)


def test_3b_hybrid_count_matches_manual_formula() -> None:
    cfg = SOREN_3B_HYBRID_CONFIG
    emb = cfg.vocab_size * cfg.embed_dim
    kv_dim = cfg.num_kv_heads * cfg.head_dim
    attn_full = 2 * cfg.embed_dim ** 2 + 2 * cfg.embed_dim * kv_dim + 2 * cfg.head_dim
    attn_linear = 4 * cfg.embed_dim ** 2 + 2 * cfg.embed_dim * cfg.num_heads + cfg.embed_dim
    ffn = 3 * cfg.embed_dim * cfg.intermediate_dim
    norms = 2 * cfg.embed_dim
    n_full = sum(1 for i in range(cfg.num_layers) if cfg._is_full_attn_layer(i))
    n_linear = cfg.num_layers - n_full
    mtp = cfg.mtp_num_heads * (cfg.embed_dim + 2 * cfg.embed_dim ** 2)

    manual = (
        emb
        + n_full * (attn_full + ffn + norms)
        + n_linear * (attn_linear + ffn + norms)
        + cfg.embed_dim
        + mtp
    )
    assert n_full == 12
    assert n_linear == 36
    assert cfg.param_estimate() == manual == 3_232_252_928
    assert cfg.active_params_per_token() == manual - mtp


def test_3b_tier_never_instantiates_model_weights(monkeypatch) -> None:
    def _forbid(*_args, **_kwargs):
        raise AssertionError("estimate_tier must never instantiate Veyra007ForCausalLM")

    monkeypatch.setattr(veyra007_008, "Veyra007ForCausalLM", _forbid)
    for cfg in (SOREN_3B_CONFIG, SOREN_3B_HYBRID_CONFIG):
        est = estimate_tier(cfg)
        assert est["param_estimate"] > 3_000_000_000
        assert not any(isinstance(v, torch.Tensor) for v in est.values())


def test_hybrid_trades_kv_cache_for_recurrent_state() -> None:
    dense = estimate_tier(SOREN_3B_CONFIG)
    hybrid = estimate_tier(SOREN_3B_HYBRID_CONFIG)
    assert hybrid["kv_bearing_layers"] == 12
    assert hybrid["recurrent_layers"] == 36
    # KV cache is 4x smaller (12 full-attn layers instead of 48) ...
    assert hybrid["kv_cache_gb_per_1k_tokens"] == pytest.approx(
        dense["kv_cache_gb_per_1k_tokens"] / 4, abs=1e-6
    )
    # ... paid for with a constant per-sequence recurrent state and more params.
    assert hybrid["recurrent_state_gb"] > 0.0
    assert hybrid["recurrent_state_gb"] < 0.1
    assert hybrid["param_estimate"] > dense["param_estimate"]


def test_tier_specs_are_pure_configs_without_tensors() -> None:
    assert SOREN_TIER_SPECS["3b-dense"] is SOREN_3B_CONFIG
    assert SOREN_TIER_SPECS["3b-hybrid"] is SOREN_3B_HYBRID_CONFIG
    for name, cfg in SOREN_TIER_SPECS.items():
        assert not isinstance(cfg, torch.nn.Module), name
        assert not any(isinstance(v, torch.Tensor) for v in vars(cfg).values()), name
        assert cfg.param_estimate() > 0, name
        assert 0 < cfg.active_params_per_token() <= cfg.param_estimate(), name
    assert SOREN_TIER_SPECS["3b-hybrid"].architecture_version == "veyra-008-hybrid"
    assert SOREN_TIER_SPECS["7b-moe-a2b"].architecture_version == "veyra-007-moe"


def test_yaml_sizing_specs_match_code() -> None:
    yaml = pytest.importorskip("yaml")
    cases = (
        ("soren_3b_dense.yaml", SOREN_3B_CONFIG),
        ("soren_3b_hybrid.yaml", SOREN_3B_HYBRID_CONFIG),
    )
    for filename, cfg in cases:
        path = REPO_ROOT / "ml" / "configs" / "soren" / filename
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        accounting = raw["parameter_accounting"]
        assert accounting["total_parameters"] == cfg.param_estimate(), filename
        assert accounting["active_parameters_per_token"] == cfg.active_params_per_token(), filename
        assert raw["status"] == "SIZING_SPEC_ONLY"
        assert raw["claims"]["trained"] is False
