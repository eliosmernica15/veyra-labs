#!/usr/bin/env python3
"""Tests for the Soren family (native Veyra-007-derived architecture)."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
from ml.models.soren import (
    SOREN_3B_CONFIG,
    SOREN_FAMILY_ID,
    build_soren_125m,
    soren_release_id,
)
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM


def _tiny_config() -> Veyra007Config:
    return Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=96,
        context_length=32,
        embed_dim=48,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=96,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=1,
    )


@pytest.fixture(scope="module")
def soren_125m() -> tuple[Veyra007ForCausalLM, Veyra007Config]:
    return build_soren_125m()


def test_soren_125m_param_accounting(soren_125m: tuple[Veyra007ForCausalLM, Veyra007Config]) -> None:
    model, config = soren_125m
    assert config.param_estimate() == model.num_parameters() == 124_278_528
    assert config.active_params_per_token() == 121_917_696


def test_tiny_forward_backward() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = Veyra007ForCausalLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    y = torch.randint(0, cfg.vocab_size, (2, 8))

    loss = model.compute_loss((x, y))
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)


def test_safetensors_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    cfg = _tiny_config()
    model = Veyra007ForCausalLM(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        expected = model(x)

    ckpt_dir = tmp_path / "soren_tiny"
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
    with torch.no_grad():
        actual = loaded(x)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_soren_3b_sizing_spec_allocates_no_weights() -> None:
    assert isinstance(SOREN_3B_CONFIG, Veyra007Config)
    assert not isinstance(SOREN_3B_CONFIG, torch.nn.Module)
    assert 2_900_000_000 <= SOREN_3B_CONFIG.param_estimate() <= 3_100_000_000
    assert SOREN_3B_CONFIG.num_layers == 48
    assert SOREN_3B_CONFIG.embed_dim == 2048
    # Sizing spec only: the config holds no tensor weights.
    assert not any(isinstance(v, torch.Tensor) for v in vars(SOREN_3B_CONFIG).values())


def test_release_id_helper() -> None:
    assert SOREN_FAMILY_ID == "soren"
    assert soren_release_id("125m", "0.1") == "soren-125m-v0.1"
    assert soren_release_id("3b", "v0.2") == "soren-3b-v0.2"
