#!/usr/bin/env python3
"""Fast tests for the Soren-MoE-350M CPU smoke script helpers.

The full 350M model is never built or trained here: the ``--dry-run`` path only
resolves the architecture plan (exact parameter count) from
``soren_moe_350m_config()``, and the safetensors round-trip / expert-telemetry
checks run on a scaled-down twin with identical MoE ratios (1 shared +
8 routed, top-2, same loss coefficients, MTP=2).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ml.models.soren import soren_moe_350m_config
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from scripts import soren_moe350_cpu_smoke as smoke

SOREN_MOE_350M_PARAMETERS = 349_075_200
SOREN_MOE_350M_ACTIVE_PARAMETERS = 144_994_560


def _tiny_moe_config(**overrides) -> Veyra007Config:
    """Scaled-down MoE twin: identical MoE ratios/coefficients, tiny dims."""
    values = dict(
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
    values.update(overrides)
    return Veyra007Config(**values)


# ---------------------------------------------------------------------------
# Memory preflight
# ---------------------------------------------------------------------------


def test_memory_preflight_refuses_when_free_ram_is_below_estimate() -> None:
    with pytest.raises(smoke.InsufficientMemoryError, match="Refusing to run"):
        smoke.check_memory_preflight(required_mb=8192.0, available_mb=1024.0)

    report = smoke.check_memory_preflight(required_mb=1024.0, available_mb=8192.0)
    assert report["refused"] is False
    assert report["estimated_need_mb"] == 1024.0
    assert report["available_mb"] == 8192.0

    dry = smoke.preflight_report(required_mb=8192.0, available_mb=1024.0)
    assert dry["would_refuse"] is True


def test_memory_estimate_grows_with_batch_and_sequence_length() -> None:
    config = soren_moe_350m_config()
    small = smoke.estimate_training_memory_mb(config, batch_size=1, seq_len=32)
    larger = smoke.estimate_training_memory_mb(config, batch_size=2, seq_len=64)
    assert 0 < small < larger
    # fp32 weights + grads + AdamW moments alone are ~5.3 GB for 349M params.
    assert small > 5_000.0


# ---------------------------------------------------------------------------
# Deterministic synthetic batches
# ---------------------------------------------------------------------------


def test_synthetic_batches_are_deterministic_and_next_token_shifted() -> None:
    config = _tiny_moe_config()
    x1, y1 = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=7, step=0)
    x2, y2 = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=7, step=0)
    x3, _ = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=7, step=1)

    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not torch.equal(x1, x3)
    assert x1.shape == y1.shape == (2, 8)
    assert int(x1.min()) >= 0 and int(x1.max()) < config.vocab_size
    assert torch.equal(y1[:, :-1], x1[:, 1:])


# ---------------------------------------------------------------------------
# Expert telemetry (tiny twin only; exposes what the model already records)
# ---------------------------------------------------------------------------


def test_expert_telemetry_reflects_routing_on_tiny_twin() -> None:
    torch.manual_seed(0)
    config = _tiny_moe_config()
    model = Veyra007ForCausalLM(config)
    x, y = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=3)
    loss = model.compute_loss((x, y))
    assert torch.isfinite(loss)

    telemetry = smoke.collect_expert_telemetry(model)
    assert telemetry["exposed"] is True
    assert len(telemetry["layers"]) == config.num_layers
    for entry in telemetry["layers"]:
        counts = entry["expert_token_counts"]
        assert len(counts) == config.num_routed_experts
        assert sum(counts) == x.numel() * config.num_experts_per_tok
        for key in (
            "active_experts_fraction",
            "imbalance_cv",
            "capacity_limit",
            "would_drop_tokens_at_capacity",
            "router_z_loss",
            "balance_loss",
        ):
            assert key in entry


def test_expert_telemetry_reports_not_exposed_for_dense_model() -> None:
    config = _tiny_moe_config(num_shared_experts=0, num_routed_experts=0)
    model = Veyra007ForCausalLM(config)
    x, y = smoke.make_synthetic_batch(config, batch_size=1, seq_len=8, seed=3)
    model.compute_loss((x, y))

    telemetry = smoke.collect_expert_telemetry(model)
    assert telemetry["exposed"] is False
    assert telemetry["layers"] == []


# ---------------------------------------------------------------------------
# Safetensors checkpoint save / reload verification (tiny twin, not the 350M)
# ---------------------------------------------------------------------------


def test_checkpoint_reload_verifies_parameter_count_and_loss(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = _tiny_moe_config()
    model = Veyra007ForCausalLM(config)
    assert config.param_estimate() == model.num_parameters()

    eval_batch = smoke.make_synthetic_batch(config, batch_size=1, seq_len=8, seed=11)
    expected_loss = smoke.compute_eval_loss(model, eval_batch)

    checkpoint_dir = tmp_path / "tiny_moe350_smoke"
    weights_path = smoke.save_smoke_checkpoint(
        checkpoint_dir,
        model,
        config,
        losses=[expected_loss],
        eval_loss=expected_loss,
        steps=1,
        batch_size=1,
        seq_len=8,
        tokens_seen=8,
    )
    assert weights_path.suffix == ".safetensors"
    assert weights_path.is_file()

    report = smoke.verify_checkpoint_reload(
        weights_path,
        expected_parameter_count=model.num_parameters(),
        expected_eval_loss=expected_loss,
        eval_batch=eval_batch,
    )
    assert report["verified"] is True
    assert report["parameter_count"] == model.num_parameters()
    assert report["config_parameter_count"] == model.num_parameters()
    assert report["eval_loss_delta"] <= smoke.EVAL_LOSS_ATOL

    stale = smoke.verify_checkpoint_reload(
        weights_path,
        expected_parameter_count=model.num_parameters(),
        expected_eval_loss=expected_loss + 1.0,
        eval_batch=eval_batch,
    )
    assert stale["verified"] is False
    assert stale["eval_loss_delta"] > smoke.EVAL_LOSS_ATOL


# ---------------------------------------------------------------------------
# Dry run: resolve the MoE-350M plan without allocating weights or training
# ---------------------------------------------------------------------------


def test_dry_run_resolves_moe350m_plan_without_training(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = smoke.main(["--dry-run"])
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)

    assert summary["label"] == smoke.SMOKE_LABEL
    assert summary["mode"] == "dry-run"
    assert summary["model"]["parameter_count"] == SOREN_MOE_350M_PARAMETERS
    assert summary["model"]["active_parameters_per_token"] == SOREN_MOE_350M_ACTIVE_PARAMETERS
    assert summary["model"]["num_shared_experts"] == 1
    assert summary["model"]["num_routed_experts"] == 8
    assert summary["model"]["num_experts_per_tok"] == 2
    assert summary["plan"]["steps"] == 2
    assert summary["plan"]["batch_size"] == 1
    assert summary["plan"]["seq_len"] == 32
    assert summary["training"] is None
    assert summary["checkpoint"] is None
    assert summary["memory_preflight"]["estimated_need_mb"] > 5_000.0
    assert "torch_version" in summary["environment"]


def test_plan_validation_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError):
        smoke.SmokePlan(steps=0).validate()
    with pytest.raises(ValueError):
        smoke.SmokePlan(seq_len=1).validate()
