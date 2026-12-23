#!/usr/bin/env python3
"""Bounded CPU smoke and deterministic-resume tests for training Soren (Veyra-007)."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ml.models.loader import load_any_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.training.train_loop import train

VOCAB_SIZE = 32
CONTEXT_LENGTH = 16


def _tiny_soren_config(**overrides) -> Veyra007Config:
    """Tiny Soren-style Veyra-007 config (deliberately not the 125M) so tests stay fast."""
    values = dict(
        architecture_version="veyra-007",
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=2,
        mtp_loss_weight=0.25,
        num_shared_experts=0,
        num_routed_experts=0,
        num_experts_per_tok=2,
        hybrid_linear_attention=False,
    )
    values.update(overrides)
    return Veyra007Config(**values)


def _write_dataset(tmp_path: Path) -> Path:
    vocab = {"</s>": 0, "<pad>": 1, "[UNK]": 2}
    vocab.update({f"w{i}": i + 3 for i in range(VOCAB_SIZE - 3)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    tokenizer_sha = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()

    generator = torch.Generator().manual_seed(7)
    samples = []
    for _ in range(6):
        x = torch.randint(3, VOCAB_SIZE, (CONTEXT_LENGTH,), generator=generator)
        y = torch.roll(x, shifts=-1)
        y[-1] = 3
        samples.append((x, y))

    payload = {
        "samples": samples,
        "split": "train",
        "context_length": CONTEXT_LENGTH,
        "vocab_size": VOCAB_SIZE,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_sha,
        "dataset_version": "soren-wp06-unit",
        "manifest_sha256": "soren-wp06-manifest",
        "documents": [{"normalized_content_sha256": "doc-soren-wp06"}],
    }
    data_path = tmp_path / "train.pt"
    # Repo-safe dataset format: torch.save files load via the weights-only loader
    # (legacy pickle datasets are rejected by ml.data.serialization.load_dataset).
    torch.save(payload, data_path)
    return data_path


@pytest.mark.parametrize(
    ("overrides", "expected_arch"),
    [
        ({}, "veyra-007"),
        ({"num_shared_experts": 1, "num_routed_experts": 2, "num_experts_per_tok": 1}, "veyra-007-moe"),
        ({"hybrid_linear_attention": True, "full_attn_interval": 2}, "veyra-008-hybrid"),
    ],
    ids=["dense", "moe", "hybrid"],
)
def test_soren_variants_train_and_resume_from_checkpoint_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict,
    expected_arch: str,
) -> None:
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))
    data_path = _write_dataset(tmp_path)
    config = _tiny_soren_config(**overrides)
    assert config.architecture_version == expected_arch

    checkpoint, model, losses = train(
        data_path=data_path,
        output_dir=tmp_path / "run",
        steps=1,
        batch_size=2,
        lr=1e-3,
        checkpoint_interval=1,
        seed=11,
        architecture_config=config,
    )
    assert isinstance(model, Veyra007ForCausalLM)
    assert len(losses) == 1 and math.isfinite(losses[0])
    state = torch.load(checkpoint, weights_only=False, map_location="cpu")
    assert state["config"]["architecture_version"] == expected_arch
    assert state["step"] == 1

    # Dispatch from a loaded checkpoint state (no architecture_config is passed).
    _, resumed_model, resumed_losses = train(
        data_path=data_path,
        output_dir=tmp_path / "resumed",
        steps=1,
        batch_size=2,
        lr=1e-3,
        checkpoint_interval=1,
        seed=11,
        resume_from=checkpoint,
    )
    assert isinstance(resumed_model, Veyra007ForCausalLM)
    assert resumed_model.config.architecture_version == expected_arch
    assert len(resumed_losses) == 2
    assert all(math.isfinite(loss) for loss in resumed_losses)


def test_soren_train_smoke_and_deterministic_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))
    data_path = _write_dataset(tmp_path)
    config = _tiny_soren_config()
    common = dict(
        data_path=data_path,
        batch_size=2,
        lr=1e-3,
        warmup_steps=0,
        min_lr_ratio=1.0,  # constant LR: a split run must not see a different cosine horizon
        checkpoint_interval=3,
        accumulation_steps=2,
        seed=123,
        save_safetensors=True,
    )

    full_dir = tmp_path / "full"
    full_checkpoint, full_model, full_losses = train(
        output_dir=full_dir, steps=6, architecture_config=config, **common
    )
    assert len(full_losses) == 6
    assert all(math.isfinite(loss) and loss > 0 for loss in full_losses)

    full_state = torch.load(full_checkpoint, weights_only=False, map_location="cpu")
    assert full_state["step"] == 6
    assert full_state["optimizer_steps"] == 6
    assert full_state["meaningful_tokens_seen"] == 6 * 2 * 2 * CONTEXT_LENGTH
    assert full_state["config"]["architecture_version"] == "veyra-007"
    assert full_state["config"]["mtp_num_heads"] == 2
    assert set(full_state["model_state_dict"]) == set(full_model.state_dict())
    assert (full_dir / "checkpoint_step_3.pt").is_file()
    assert (full_dir / "checkpoint_step_6.pt").is_file()

    # No silent CPU fallback claim: this test runs on CPU and the checkpoint must say so.
    hardware = full_state["hardware_info"]
    assert hardware["device"] == "cpu"
    if not torch.cuda.is_available():
        assert hardware["cuda_available"] is False
        assert hardware["cuda_device_name"] is None

    # The saved .pt and the safetensors export both reload through the unified loader.
    loaded_model, _, loaded_config = load_any_checkpoint(full_checkpoint)
    assert isinstance(loaded_model, Veyra007ForCausalLM)
    assert loaded_config.mtp_num_heads == 2
    for name, tensor in full_model.state_dict().items():
        assert torch.equal(loaded_model.state_dict()[name], tensor)

    safetensors_model, _, safetensors_config = load_any_checkpoint(full_dir / "safetensors_final")
    assert isinstance(safetensors_model, Veyra007ForCausalLM)
    assert safetensors_config.architecture_version == "veyra-007"

    part1_dir = tmp_path / "part1"
    _, _, part1_losses = train(
        output_dir=part1_dir, steps=3, architecture_config=config, **common
    )
    assert part1_losses == pytest.approx(full_losses[:3], rel=1e-6, abs=1e-8)

    # Fresh model instance built only from the checkpoint state, then 3 more steps.
    part2_checkpoint, resumed_model, resumed_losses = train(
        output_dir=tmp_path / "part2",
        steps=3,
        resume_from=part1_dir / "checkpoint_step_3.pt",
        **common,
    )
    assert len(resumed_losses) == 6
    assert resumed_losses[:3] == pytest.approx(part1_losses, rel=1e-6, abs=1e-8)
    assert resumed_losses == pytest.approx(full_losses, rel=1e-6, abs=1e-8)
    for name, tensor in full_model.state_dict().items():
        assert torch.allclose(resumed_model.state_dict()[name], tensor, atol=1e-6, rtol=1e-5)

    resumed_state = torch.load(part2_checkpoint, weights_only=False, map_location="cpu")
    assert resumed_state["step"] == 6
    assert resumed_state["optimizer_steps"] == 6
    assert resumed_state["parent_checkpoint"] == str(part1_dir / "checkpoint_step_3.pt")

