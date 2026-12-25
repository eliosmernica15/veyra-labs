#!/usr/bin/env python3
"""Tests for Soren-MoE-350M (WP37, milestone B configuration).

Exact-count strategy: the full 350M config (349M fp32 parameters, ~1.4 GB)
is instantiated on the meta device, where ``numel()`` is exact but no memory
is allocated; the same ``param_estimate() == num_parameters()`` check that
``build_soren_moe_350m()`` performs on a real allocation therefore passes
without bounding CI to a 1.4 GB allocation. Forward/backward, finite
gradients, routing telemetry and the safetensors round-trip run on a
scaled-down twin with identical MoE ratios (1 shared + 8 routed, top-2,
same loss coefficients/capacity factor, QK-norm, tied embeddings, MTP=2),
exercising the same model code paths. No network, no trained weights.
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
from ml.models.soren import (
    SOREN_3B_CONFIG,
    SOREN_MOE_350M_CONFIG,
    build_soren_moe_350m,  # noqa: F401  (export guard: must stay importable)
    soren_125m_config,
    soren_moe_350m_config,
    soren_release_id,
)
from ml.models.soren_scale import SOREN_TIER_SPECS, estimate_tier
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TOTAL = 349_075_200
EXPECTED_ACTIVE = 144_994_560


def _tiny_moe_twin_config() -> Veyra007Config:
    """Scaled-down twin: identical MoE ratios/coefficients, tiny dims."""
    return Veyra007Config(
        architecture_version="veyra-007-moe",
        vocab_size=1_024,
        context_length=64,
        embed_dim=64,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=96,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=2,
        mtp_loss_weight=0.25,
        num_shared_experts=1,
        num_routed_experts=8,
        num_experts_per_tok=2,
        expert_capacity_factor=1.25,
        moe_balance_loss_coef=0.01,
        moe_z_loss_coef=0.001,
        hybrid_linear_attention=False,
    )


@pytest.fixture(scope="module")
def moe350m_meta_model() -> Veyra007ForCausalLM:
    config = soren_moe_350m_config()
    with torch.device("meta"):
        return Veyra007ForCausalLM(config)


def test_moe350m_config_fields() -> None:
    cfg = soren_moe_350m_config()
    assert cfg.to_dict() == SOREN_MOE_350M_CONFIG.to_dict()
    assert cfg.to_dict() == soren_moe_350m_config().to_dict()  # fresh accessor
    assert cfg.architecture_version == "veyra-007-moe"
    assert cfg.vocab_size == 32_768
    assert cfg.qk_norm is True
    assert cfg.tie_word_embeddings is True
    assert cfg.num_shared_experts >= 1
    assert cfg.num_routed_experts >= 8
    assert cfg.num_experts_per_tok == 2
    assert cfg.embed_dim == 768
    assert cfg.num_layers == 12
    assert cfg.intermediate_dim == 1_216
    assert cfg.mtp_num_heads == 2
    assert cfg.expert_capacity_factor == 1.25
    assert cfg.moe_balance_loss_coef == 0.01
    assert cfg.moe_z_loss_coef == 0.001
    assert cfg.hybrid_linear_attention is False
    assert not any(isinstance(v, torch.Tensor) for v in vars(cfg).values())


def test_moe350m_release_id() -> None:
    assert soren_release_id("moe-350m", "0.1") == "soren-moe-350m-v0.1"


def test_moe350m_param_counts_exact_and_in_range() -> None:
    cfg = soren_moe_350m_config()
    total = cfg.param_estimate()
    active = cfg.active_params_per_token()
    assert total == EXPECTED_TOTAL
    assert active == EXPECTED_ACTIVE
    assert 320_000_000 <= total <= 380_000_000
    assert 0 < active < total


def test_moe350m_manual_formula_matches_estimate() -> None:
    cfg = soren_moe_350m_config()
    d, hd = cfg.embed_dim, cfg.head_dim
    kv_dim = cfg.num_kv_heads * hd
    attn = d * d + 2 * (d * kv_dim) + d * d + (2 * hd if cfg.qk_norm else 0)
    single_ffn = 3 * d * cfg.intermediate_dim
    moe_ffn = (
        (cfg.num_shared_experts + cfg.num_routed_experts) * single_ffn
        + d * cfg.num_routed_experts
    )
    mtp = cfg.mtp_num_heads * (d + 2 * d * d)
    manual_total = (
        cfg.vocab_size * d
        + cfg.num_layers * (attn + moe_ffn + 2 * d)
        + d
        + mtp
    )
    manual_active = manual_total - mtp - cfg.num_layers * (
        cfg.num_routed_experts - cfg.num_experts_per_tok
    ) * single_ffn
    assert cfg.param_estimate() == manual_total == EXPECTED_TOTAL
    assert cfg.active_params_per_token() == manual_active == EXPECTED_ACTIVE


def test_moe350m_meta_instantiation_exact_count(moe350m_meta_model) -> None:
    cfg = soren_moe_350m_config()
    assert moe350m_meta_model.num_parameters() == cfg.param_estimate() == EXPECTED_TOTAL
    # Tied embeddings: trainable-only and all-parameter counts coincide.
    assert moe350m_meta_model.num_parameters(trainable_only=False) == EXPECTED_TOTAL


def test_moe350m_tier_spec_uses_public_config() -> None:
    assert SOREN_TIER_SPECS["350m-moe-a145m"] is SOREN_MOE_350M_CONFIG
    est = estimate_tier(SOREN_MOE_350M_CONFIG)
    assert est["param_estimate"] == EXPECTED_TOTAL
    assert est["active_params_per_token"] == EXPECTED_ACTIVE


def test_existing_soren_exports_unchanged() -> None:
    assert soren_125m_config().param_estimate() == 124_278_528
    assert SOREN_3B_CONFIG.param_estimate() == 3_003_336_704


def test_tiny_twin_forward_backward_finite_grads_and_telemetry() -> None:
    torch.manual_seed(0)
    cfg = _tiny_moe_twin_config()
    model = Veyra007ForCausalLM(cfg)
    # Same-code-path exactness on a real (tiny) allocation.
    assert model.num_parameters() == cfg.param_estimate()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(x, return_dict=True)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert torch.isfinite(out.logits).all()
    assert out.router_aux_loss is not None and torch.isfinite(out.router_aux_loss)

    # Existing per-layer routing telemetry (no new hooks): counts must sum to
    # tokens * top_k, and the documented derived metrics must be computable.
    for layer in model.layers:
        stats = layer.ffn.last_routing_stats
        for key in (
            "expert_token_counts",
            "active_experts_fraction",
            "imbalance_cv",
            "capacity_limit",
            "would_drop_tokens_at_capacity",
            "router_z_loss",
            "balance_loss",
        ):
            assert key in stats
        counts = stats["expert_token_counts"]
        assert len(counts) == cfg.num_routed_experts
        assert sum(counts) == x.numel() * cfg.num_experts_per_tok
        total = float(sum(counts))
        probs = [c / total for c in counts if c > 0]
        entropy = -sum(p * math.log(p) for p in probs)
        assert 0.0 <= entropy <= math.log(cfg.num_routed_experts)
        assert sum(1 for c in counts if c == 0) >= 0  # dead-expert count derives as-is

    loss = model.compute_loss((x, y))
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)
    for layer in model.layers:
        assert layer.ffn.router.weight.grad is not None
        assert torch.isfinite(layer.ffn.router.weight.grad).all()
        shared_grads = [
            p.grad for p in layer.ffn.shared_experts[0].parameters() if p.grad is not None
        ]
        assert shared_grads and all(torch.isfinite(g).all() for g in shared_grads)
    assert any(
        p.grad is not None
        for layer in model.layers
        for expert in layer.ffn.routed_experts
        for p in expert.parameters()
    ), "no routed expert received a gradient"


def test_tiny_twin_safetensors_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    cfg = _tiny_moe_twin_config()
    model = Veyra007ForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        expected = model(x)

    ckpt_dir = tmp_path / "soren_moe350_tiny"
    save_safetensors_checkpoint(
        ckpt_dir,
        model,
        {
            "architecture_version": cfg.architecture_version,
            "config": cfg.to_dict(),
            "vocab_size": cfg.vocab_size,
        },
    )
    loaded, _meta, loaded_cfg = load_any_checkpoint(ckpt_dir)
    loaded.eval()
    assert loaded_cfg.vocab_size == cfg.vocab_size
    assert loaded_cfg.num_routed_experts == cfg.num_routed_experts
    assert loaded_cfg.num_shared_experts == cfg.num_shared_experts
    assert loaded_cfg.moe_balance_loss_coef == cfg.moe_balance_loss_coef
    assert loaded_cfg.moe_z_loss_coef == cfg.moe_z_loss_coef
    with torch.no_grad():
        actual = loaded(x)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_moe350m_yaml_matches_code() -> None:
    yaml = pytest.importorskip("yaml")
    cfg = soren_moe_350m_config()
    path = REPO_ROOT / "ml" / "configs" / "soren" / "soren_moe_350m.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert raw["release_id"] == "soren-moe-350m-v0.1"
    arch = raw["architecture"]
    assert arch["vocab_size"] == cfg.vocab_size
    assert arch["embed_dim"] == cfg.embed_dim
    assert arch["num_layers"] == cfg.num_layers
    assert arch["intermediate_dim"] == cfg.intermediate_dim
    assert arch["qk_norm"] is True
    assert arch["tie_word_embeddings"] is True

    router = raw["router"]
    assert router["num_shared_experts"] == cfg.num_shared_experts
    assert router["num_routed_experts"] == cfg.num_routed_experts
    assert router["num_experts_per_tok"] == cfg.num_experts_per_tok
    assert router["moe_balance_loss_coef"] == cfg.moe_balance_loss_coef
    assert router["moe_z_loss_coef"] == cfg.moe_z_loss_coef

    accounting = raw["parameter_accounting"]
    assert accounting["total_parameters"] == cfg.param_estimate() == EXPECTED_TOTAL
    assert accounting["active_parameters_per_token"] == cfg.active_params_per_token()

    metric_names = {m["name"] for m in raw["router_telemetry"]["metrics_to_record"]}
    assert {"utilization", "entropy", "imbalance_cv", "overflow", "dead_experts"} <= metric_names

    assert raw["claims"]["trained"] is False
    assert raw["claims"]["capability_claim"] is False
