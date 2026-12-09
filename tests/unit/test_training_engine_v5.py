#!/usr/bin/env python3
"""Tests for HardwareInspector, WarmupCosineScheduler, AnomalyMonitor, SQLite ExperimentTracker, and exact training resume."""
from __future__ import annotations

import hashlib
from pathlib import Path
import pickle
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ml.models.veyra005 import Veyra005Config
from ml.training.experiment_tracker import ExperimentTracker
from ml.training.hardware import HardwareInspector
from ml.training.schedulers import AnomalyMonitor, EarlyStoppingController, TrainingAnomalyError, WarmupCosineScheduler
from ml.training.train_loop import train


def _make_tok_and_splits(tmp_path: Path) -> tuple[Path, Path, Path]:
    vocab = {"</s>": 0, "<pad>": 1, "[UNK]": 2}
    vocab.update({f"w{i}": i + 3 for i in range(29)})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

    train_samples = [
        (torch.tensor([3, 4, 5, 6, 7, 8, 9, 10]), torch.tensor([4, 5, 6, 7, 8, 9, 10, 0]))
        for _ in range(8)
    ]
    val_samples = [
        (torch.tensor([11, 12, 13, 14, 15, 16, 17, 18]), torch.tensor([12, 13, 14, 15, 16, 17, 18, 0]))
        for _ in range(4)
    ]
    for name, samps, doc_id in (("train", train_samples, "doc-tr"), ("val", val_samples, "doc-va")):
        payload = {
            "samples": samps,
            "split": name,
            "context_length": 8,
            "vocab_size": 32,
            "tokenizer_path": str(tok_path),
            "tokenizer_sha256": tok_sha,
            "dataset_version": "v5-unit",
            "manifest_sha256": f"{name}-m",
            "documents": [{"normalized_content_sha256": doc_id}],
        }
        with (tmp_path / f"{name}.pkl").open("wb") as f:
            pickle.dump(payload, f)
    return tok_path, tmp_path / "train.pkl", tmp_path / "val.pkl"


def test_hardware_inspector_rejects_impossible_configs():
    hw = HardwareInspector.inspect()
    assert hw["ram_total_mb"] > 100
    assert hw["sdpa_available"] is True

    huge_cfg = Veyra005Config(
        vocab_size=64000, context_length=4096, embed_dim=4096,
        num_layers=32, num_heads=32, num_kv_heads=8, intermediate_dim=11008,
    )
    check = HardwareInspector.check_training_feasibility(huge_cfg, batch_size=8, precision="fp32", requested_device="cpu")
    assert check["feasible"] is False

    fp16_cpu = HardwareInspector.check_training_feasibility(
        Veyra005Config(vocab_size=64, context_length=16, embed_dim=32, num_layers=2, num_heads=4, num_kv_heads=2, intermediate_dim=64),
        batch_size=2,
        precision="fp16",
        requested_device="cpu",
    )
    assert fp16_cpu["feasible"] is False


def test_warmup_cosine_scheduler_and_anomaly_monitor():
    param = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.AdamW([param], lr=1e-3)
    sched = WarmupCosineScheduler(opt, max_lr=1e-3, total_steps=10, warmup_steps=2, min_lr_ratio=0.1)
    assert sched.last_lr == pytest.approx(5e-4)
    lr1 = sched.step()
    assert lr1 == pytest.approx(1e-3)
    saved = sched.state_dict()
    sched.step()
    sched.step()
    assert sched.last_lr < 1e-3
    sched.load_state_dict(saved)
    assert sched.last_lr == pytest.approx(1e-3)

    mon = AnomalyMonitor()
    mon.check_step(1, 2.5, 0.8, eos_prob=0.1)
    with pytest.raises(TrainingAnomalyError):
        mon.check_step(2, float("nan"), 1.0)

    es = EarlyStoppingController(patience=2, min_delta=0.01)
    assert es.update(1, 3.0)["should_stop"] is False
    assert es.update(2, 3.0)["should_stop"] is False
    assert es.update(3, 3.0)["should_stop"] is True


def test_veyra005_train_safetensors_tracker_and_deterministic_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))
    _, train_pkl, val_pkl = _make_tok_and_splits(tmp_path)

    cfg = Veyra005Config(
        architecture_version="veyra-005",
        vocab_size=32,
        context_length=8,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        intermediate_dim=64,
    )
    tracker = ExperimentTracker(experiment_root=tmp_path / "exps")

    # Continuous 4-step run
    full_dir = tmp_path / "run_full"
    _, model_full, losses_full = train(
        data_path=train_pkl,
        val_data_path=val_pkl,
        output_dir=full_dir,
        steps=4,
        batch_size=2,
        lr=2e-3,
        warmup_steps=1,
        checkpoint_interval=2,
        validation_interval=2,
        seed=99,
        architecture_config=cfg,
        save_safetensors=True,
        experiment_tracker=tracker,
    )
    assert (full_dir / "safetensors_final" / "model.safetensors").is_file()
    exps = tracker.list_experiments()
    assert len(exps) == 1
    assert exps[0]["architecture_version"] == "veyra-005"

    # Split 2 + 2 resumed run with identical seed -> MUST reproduce exact loss curve and weights!
    part1_dir = tmp_path / "run_part1"
    ckpt_part1, _, losses_p1 = train(
        data_path=train_pkl,
        val_data_path=val_pkl,
        output_dir=part1_dir,
        steps=2,
        batch_size=2,
        lr=2e-3,
        warmup_steps=1,
        checkpoint_interval=2,
        validation_interval=2,
        seed=99,
        architecture_config=cfg,
    )
    # Fix total_steps in scheduler on resume so cosine horizon matches 4 total steps
    st = torch.load(ckpt_part1, weights_only=False, map_location="cpu")
    st["scheduler_state_dict"]["total_steps"] = 4
    torch.save(st, ckpt_part1)

    part2_dir = tmp_path / "run_part2"
    _, model_resumed, losses_combined = train(
        resume_from=ckpt_part1,
        data_path=train_pkl,
        val_data_path=val_pkl,
        output_dir=part2_dir,
        steps=2,
        batch_size=2,
        lr=2e-3,
        warmup_steps=1,
        checkpoint_interval=2,
        validation_interval=2,
        seed=99,
    )

    assert len(losses_combined) == 4
    for a, b in zip(losses_full, losses_combined):
        assert a == pytest.approx(b, rel=1e-5)
    for k in model_full.state_dict():
        assert torch.allclose(model_full.state_dict()[k], model_resumed.state_dict()[k], atol=1e-5)
