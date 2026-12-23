#!/usr/bin/env python3
"""Fast tests for the Soren-125M CPU smoke script helpers.

The full 125M model is never built or trained here: the ``--dry-run`` path only
resolves the architecture plan (exact parameter count) from the config, and the
checkpoint round-trip runs on a tiny Veyra-007 config.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from scripts import soren_125m_cpu_smoke as smoke

SOREN_125M_PARAMETERS = 124_278_528


def _tiny_config(**overrides) -> Veyra007Config:
    """Tiny Soren-style Veyra-007 config so helper tests stay fast."""
    values = dict(
        architecture_version="veyra-007",
        vocab_size=48,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        intermediate_dim=32,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=1,
    )
    values.update(overrides)
    return Veyra007Config(**values)


# ---------------------------------------------------------------------------
# Memory preflight
# ---------------------------------------------------------------------------


def test_memory_preflight_refuses_when_free_ram_is_below_estimate() -> None:
    with pytest.raises(smoke.InsufficientMemoryError, match="Refusing to run"):
        smoke.check_memory_preflight(required_mb=4096.0, available_mb=1024.0)

    report = smoke.check_memory_preflight(required_mb=1024.0, available_mb=4096.0)
    assert report["refused"] is False
    assert report["estimated_need_mb"] == 1024.0
    assert report["available_mb"] == 4096.0

    dry = smoke.preflight_report(required_mb=4096.0, available_mb=1024.0)
    assert dry["would_refuse"] is True


def test_memory_estimate_grows_with_batch_and_sequence_length() -> None:
    config = _tiny_config()
    small = smoke.estimate_training_memory_mb(config, batch_size=1, seq_len=8)
    larger = smoke.estimate_training_memory_mb(config, batch_size=2, seq_len=16)
    assert 0 < small < larger


# ---------------------------------------------------------------------------
# Deterministic synthetic batches
# ---------------------------------------------------------------------------


def test_synthetic_batches_are_deterministic_and_next_token_shifted() -> None:
    config = _tiny_config()
    x1, y1 = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=7, step=0)
    x2, y2 = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=7, step=0)
    x3, _ = smoke.make_synthetic_batch(config, batch_size=2, seq_len=8, seed=7, step=1)

    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not torch.equal(x1, x3)
    assert x1.shape == y1.shape == (2, 8)
    assert int(x1.min()) >= 0 and int(x1.max()) < config.vocab_size
    assert torch.equal(y1[:, :-1], x1[:, 1:])


# ---------------------------------------------------------------------------
# Checkpoint save / reload verification (tiny model, not the 125M)
# ---------------------------------------------------------------------------


def test_checkpoint_reload_verifies_parameter_count_and_loss(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = _tiny_config()
    model = Veyra007ForCausalLM(config)
    assert config.param_estimate() == model.num_parameters()

    eval_batch = smoke.make_synthetic_batch(config, batch_size=1, seq_len=8, seed=11)
    expected_loss = smoke.compute_eval_loss(model, eval_batch)

    checkpoint = tmp_path / "tiny_smoke.pt"
    smoke.save_smoke_checkpoint(
        checkpoint,
        model,
        config,
        losses=[expected_loss],
        eval_loss=expected_loss,
        steps=1,
        batch_size=1,
        seq_len=8,
        tokens_seen=8,
    )

    report = smoke.verify_checkpoint_reload(
        checkpoint,
        expected_parameter_count=model.num_parameters(),
        expected_eval_loss=expected_loss,
        eval_batch=eval_batch,
    )
    assert report["verified"] is True
    assert report["parameter_count"] == model.num_parameters()
    assert report["config_parameter_count"] == model.num_parameters()
    assert report["eval_loss_delta"] <= smoke.EVAL_LOSS_ATOL

    stale = smoke.verify_checkpoint_reload(
        checkpoint,
        expected_parameter_count=model.num_parameters(),
        expected_eval_loss=expected_loss + 1.0,
        eval_batch=eval_batch,
    )
    assert stale["verified"] is False
    assert stale["eval_loss_delta"] > smoke.EVAL_LOSS_ATOL


# ---------------------------------------------------------------------------
# Dry run: resolve the 125M plan without training
# ---------------------------------------------------------------------------


def test_dry_run_resolves_125m_plan_without_training(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = smoke.main(["--dry-run"])
    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)

    assert summary["label"] == smoke.SMOKE_LABEL
    assert summary["mode"] == "dry-run"
    assert summary["model"]["parameter_count"] == SOREN_125M_PARAMETERS
    assert summary["plan"]["steps"] == 2
    assert summary["plan"]["batch_size"] == 1
    assert summary["plan"]["seq_len"] == 64
    assert summary["training"] is None
    assert summary["checkpoint"] is None
    assert summary["memory_preflight"]["estimated_need_mb"] > 0
    assert "torch_version" in summary["environment"]


def test_plan_validation_rejects_invalid_settings() -> None:
    with pytest.raises(ValueError):
        smoke.SmokePlan(steps=0).validate()
    with pytest.raises(ValueError):
        smoke.SmokePlan(seq_len=1).validate()
