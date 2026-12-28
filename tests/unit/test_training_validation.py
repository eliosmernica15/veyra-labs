from __future__ import annotations

import hashlib
import pickle
import random
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from ml.models.transformer import Config, VeyraPrime
from ml.data.serialization import load_dataset
from scripts.convert_legacy_dataset import convert_legacy_pickle
from ml.path_utils import portable_path_string, resolve_portable_path
from ml.training.train_loop import evaluate, train


def _samples() -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [
        (torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]), torch.tensor([2, 3, -1, -1, -1, -1, -1, -1])),
        (torch.tensor([2, 3, 4, 5, 6, 7, 8, 9]), torch.tensor([3, 4, 5, -1, -1, -1, -1, -1])),
        (torch.tensor([3, 4, 5, 6, 7, 8, 9, 10]), torch.tensor([4, -1, -1, -1, -1, -1, -1, -1])),
    ]


def _write_marker(path: str) -> None:
    Path(path).write_text("executed", encoding="utf-8")


class _UnsafeDatasetMarker:
    def __init__(self, path: Path):
        self.path = str(path)

    def __reduce__(self):
        return _write_marker, (self.path,)


def _write_tokenizer(path: Path) -> str:
    vocabulary = {"[UNK]": 0, "</s>": 1, "<pad>": 2}
    vocabulary.update({f"token-{index}": index + 3 for index in range(13)})
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_dataset(path: Path, split: str, documents: list[str],
                   tokenizer_path: Path, tokenizer_hash: str) -> None:
    payload = {
        "samples": _samples(),
        "split": split,
        "context_length": 8,
        "vocab_size": 16,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_hash,
        "manifest_sha256": f"{split}-manifest",
        "documents": [{"normalized_content_sha256": digest} for digest in documents],
    }
    torch.save(payload, path)


def test_dataset_loader_rejects_unsafe_legacy_pickle(tmp_path):
    marker = tmp_path / "pickle-executed.txt"
    legacy_path = tmp_path / "legacy.pkl"
    with legacy_path.open("wb") as output:
        pickle.dump({"samples": [], "payload": _UnsafeDatasetMarker(marker)}, output, protocol=2)

    with pytest.raises(ValueError, match="legacy pickle loading is disabled"):
        load_dataset(legacy_path)

    assert not marker.exists()


def test_legacy_conversion_requires_opt_in_and_preserves_input(tmp_path):
    marker = tmp_path / "pickle-executed.txt"
    legacy_path = tmp_path / "legacy.pkl"
    with legacy_path.open("wb") as output:
        pickle.dump({"samples": [], "payload": _UnsafeDatasetMarker(marker)}, output, protocol=2)
    safe_path = tmp_path / "converted.pt"

    with pytest.raises(ValueError, match="can execute code"):
        convert_legacy_pickle(legacy_path, safe_path)

    assert legacy_path.exists()
    assert not marker.exists()
    assert not safe_path.exists()


def test_legacy_conversion_writes_weights_only_dataset(tmp_path):
    legacy_path = tmp_path / "legacy.pkl"
    safe_path = tmp_path / "converted.pt"
    samples = [(torch.tensor([1, 2]), torch.tensor([2, 3]))]
    with legacy_path.open("wb") as output:
        pickle.dump({"samples": samples, "vocab_size": 8}, output, protocol=2)

    convert_legacy_pickle(legacy_path, safe_path, trust_legacy_pickle=True)

    converted = load_dataset(safe_path)
    assert converted["vocab_size"] == 8
    assert torch.equal(converted["samples"][0][0], samples[0][0])
    assert legacy_path.exists()


def _write_checkpoint(
    path: Path,
    tokenizer_path: Path,
    tokenizer_hash: str,
    *,
    checkpoint_tokenizer_hash: str | None = None,
) -> VeyraPrime:
    config = Config(vocab_size=16, context_length=8, embed_dim=16,
                    num_layers=1, num_heads=2, hidden_dim=32, dropout=0.3,
                    positional_encoding="learned", normalization="layernorm",
                    feed_forward_type="gelu")
    model = VeyraPrime(config)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "embed_dim": config.embed_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "hidden_dim": config.hidden_dim,
        },
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": checkpoint_tokenizer_hash or tokenizer_hash,
    }, path)
    return model


def test_portable_paths_resolve_windows_separators_and_store_project_relative(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tokenizer_path = Path("datasets/processed/tokenizer.json")
    tokenizer_path.parent.mkdir(parents=True)
    tokenizer_path.write_text("tokenizer", encoding="utf-8")
    windows_style_path = r"datasets\processed\tokenizer.json"

    assert resolve_portable_path(windows_style_path).resolve() == tokenizer_path.resolve()
    assert portable_path_string(windows_style_path) == "datasets/processed/tokenizer.json"


def test_validation_uses_eval_mode_no_grad_and_preserves_weights_and_mode():
    model = VeyraPrime(Config(vocab_size=16, context_length=8, embed_dim=16,
                              num_layers=1, num_heads=2, hidden_dim=32, dropout=0.5))
    model.train()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    original_compute_loss = model.compute_loss
    observed_calls = 0

    def verify_eval_contract(batch):
        nonlocal observed_calls
        observed_calls += 1
        assert model.training is False
        assert torch.is_grad_enabled() is False
        return original_compute_loss(batch)

    model.compute_loss = verify_eval_contract
    loss = evaluate(model, _samples(), device=torch.device("cpu"), batch_size=1)

    assert loss > 0
    assert observed_calls == len(_samples())
    assert model.training is True
    assert all(torch.equal(before[name], after) for name, after in model.state_dict().items())


def test_validation_loss_is_weighted_by_nonignored_target_tokens():
    model = VeyraPrime(Config(vocab_size=16, context_length=8, embed_dim=16,
                              num_layers=1, num_heads=2, hidden_dim=32, dropout=0.4))
    samples = _samples()[:2]
    model.eval()
    with torch.no_grad():
        losses = [
            model.compute_loss((x.unsqueeze(0), y.unsqueeze(0))).item()
            for x, y in samples
        ]
    weights = [int((y != -1).sum().item()) for _, y in samples]
    expected = sum(loss * count for loss, count in zip(losses, weights)) / sum(weights)

    assert evaluate(model, samples, device=torch.device("cpu")) == pytest.approx(expected)


def test_train_counts_only_supervised_targets_validates_and_saves_exclusively(tmp_path, monkeypatch):
    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"
    tokenizer_path = tmp_path / "datasets" / "processed" / "tokenizer.json"
    tokenizer_path.parent.mkdir(parents=True)
    tokenizer_hash = _write_tokenizer(tokenizer_path)
    _write_dataset(train_path, "train", ["train-a", "train-b"], tokenizer_path, tokenizer_hash)
    _write_dataset(val_path, "val", ["val-a"], tokenizer_path, tokenizer_hash)
    checkpoint = tmp_path / "parent.pt"
    _write_checkpoint(checkpoint, tokenizer_path, tokenizer_hash)
    windows_style_tokenizer_path = r"datasets\processed\tokenizer.json"
    for dataset_path in (train_path, val_path):
        dataset = torch.load(dataset_path, weights_only=True, map_location="cpu")
        dataset["tokenizer_path"] = windows_style_tokenizer_path
        torch.save(dataset, dataset_path)
    checkpoint_state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    checkpoint_state["tokenizer_path"] = windows_style_tokenizer_path
    torch.save(checkpoint_state, checkpoint)
    monkeypatch.chdir(tmp_path)
    output_dir = tmp_path / "candidate"
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))
    seed = 7
    batch_size = 2
    accumulation_steps = 2
    selection = random.Random(seed)
    expected_tokens = 0
    samples = _samples()
    for _ in range(batch_size * accumulation_steps):
        expected_tokens += int((samples[selection.randrange(len(samples))][1] != -1).sum().item())

    result_path, model, losses = train(
        model_path=checkpoint,
        data_path=train_path,
        output_dir=output_dir,
        val_data_path=val_path,
        steps=1,
        batch_size=batch_size,
        accumulation_steps=accumulation_steps,
        checkpoint_interval=1,
        validation_interval=1,
        lr=1e-3,
        seed=seed,
    )

    assert result_path == output_dir / "checkpoint_final.pt"
    assert (output_dir / "checkpoint_step_1.pt").is_file()
    assert len(losses) == 1
    assert model.training is True
    state = torch.load(result_path, weights_only=True, map_location="cpu")
    assert state["meaningful_tokens_seen"] == expected_tokens
    assert state["tokens_seen"] == expected_tokens
    assert state["parent_checkpoint"] == str(checkpoint)
    assert state["tokenizer_path"] == "datasets/processed/tokenizer.json"
    assert state["validation_losses"][0]["step"] == 1
    assert state["validation_losses"][0]["loss"] > 0
    assert state["validation_dataset_file_sha256"] == hashlib.sha256(val_path.read_bytes()).hexdigest()
    assert state["gradient_norm"] > 0
    assert state["tokens_per_second"] > 0
    assert state["hardware_info"]["device"] == "cpu"
    assert state["config"]["positional_encoding"] == "learned"
    assert state["config"]["normalization"] == "layernorm"
    assert state["config"]["feed_forward_type"] == "gelu"
    assert state["config"]["num_kv_heads"] == state["config"]["num_heads"]

    checkpoint_hash = hashlib.sha256(result_path.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        train(
            model_path=checkpoint,
            data_path=train_path,
            output_dir=output_dir,
            val_data_path=val_path,
            steps=1,
            batch_size=batch_size,
            checkpoint_interval=1,
            seed=seed,
        )
    assert hashlib.sha256(result_path.read_bytes()).hexdigest() == checkpoint_hash


def test_warmup_cosine_scheduler_state_restores_on_resume(tmp_path, monkeypatch):
    train_path = tmp_path / "train.pt"
    torch.save({"samples": _samples(), "vocab_size": 16, "context_length": 8}, train_path)
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))

    first_path, _, _ = train(
        data_path=train_path,
        output_dir=tmp_path / "first",
        steps=3,
        batch_size=1,
        checkpoint_interval=1,
        lr=0.01,
        warmup_steps=1,
        seed=3,
    )
    initial_state = torch.load(first_path, weights_only=True, map_location="cpu")
    assert initial_state["config"]["positional_encoding"] == "rope"
    assert initial_state["config"]["normalization"] == "rmsnorm"
    assert initial_state["config"]["feed_forward_type"] == "swiglu"
    assert initial_state["config"]["num_kv_heads"] == initial_state["config"]["num_heads"]
    checkpoint_path = tmp_path / "first" / "checkpoint_step_1.pt"
    first_state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    assert first_state["lr_schedule"] == "warmup_cosine"
    # Current WarmupCosineScheduler state contract (see
    # tests/unit/test_training_engine_v5.py): exact step/LR semantics, with
    # max_lr/min_lr/current_step instead of the legacy step/base_lr names.
    assert first_state["scheduler_state_dict"] == {
        "current_step": 1,
        "total_steps": 3,
        "warmup_steps": 1,
        "max_lr": 0.01,
        "min_lr": 0.001,
    }

    resumed_path, _, _ = train(
        resume_from=checkpoint_path,
        data_path=train_path,
        output_dir=tmp_path / "resumed",
        steps=1,
        batch_size=1,
        checkpoint_interval=1,
        seed=3,
    )
    resumed_state = torch.load(resumed_path, weights_only=True, map_location="cpu")
    assert resumed_state["scheduler_state_dict"]["current_step"] == 2
    assert resumed_state["scheduler_state_dict"]["total_steps"] == 3
    assert resumed_state["lr_schedule"] == "warmup_cosine"


@pytest.mark.parametrize("failure", ["loss", "gradient"])
def test_training_fails_on_nonfinite_loss_or_gradient(tmp_path, monkeypatch, failure):
    train_path = tmp_path / "train.pt"
    torch.save({"samples": _samples(), "vocab_size": 16, "context_length": 8}, train_path)
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))
    original_compute_loss = VeyraPrime.compute_loss

    def failing_compute_loss(model, batch):
        loss = original_compute_loss(model, batch)
        if failure == "loss":
            return loss * float("nan")
        parameter = next(model.parameters())
        parameter.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        return loss

    monkeypatch.setattr(VeyraPrime, "compute_loss", failing_compute_loss)
    with pytest.raises(FloatingPointError, match="Nonfinite training loss|Nonfinite gradient"):
        train(
            data_path=train_path,
            output_dir=tmp_path / "candidate",
            steps=1,
            batch_size=1,
            checkpoint_interval=1,
        )


def test_train_rejects_split_leakage_and_checkpoint_tokenizer_mismatch(tmp_path, monkeypatch):
    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_hash = _write_tokenizer(tokenizer_path)
    _write_dataset(train_path, "train", ["overlap"], tokenizer_path, tokenizer_hash)
    _write_dataset(val_path, "val", ["overlap"], tokenizer_path, tokenizer_hash)
    checkpoint = tmp_path / "parent.pt"
    _write_checkpoint(checkpoint, tokenizer_path, tokenizer_hash)
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))

    with pytest.raises(ValueError, match="overlapping documents"):
        train(model_path=checkpoint, data_path=train_path, val_data_path=val_path,
              output_dir=tmp_path / "candidate", steps=1)

    _write_dataset(val_path, "val", ["held-out"], tokenizer_path, tokenizer_hash)
    mismatched_checkpoint = tmp_path / "mismatched.pt"
    another_tokenizer = tmp_path / "another-tokenizer.json"
    another_hash = _write_tokenizer(another_tokenizer)
    _write_checkpoint(mismatched_checkpoint, another_tokenizer, another_hash)
    with pytest.raises(ValueError, match="tokenizer path"):
        train(model_path=mismatched_checkpoint, data_path=train_path, val_data_path=val_path,
              output_dir=tmp_path / "candidate", steps=1)

    mismatched_hash_checkpoint = tmp_path / "mismatched-hash.pt"
    _write_checkpoint(
        mismatched_hash_checkpoint,
        tokenizer_path,
        tokenizer_hash,
        checkpoint_tokenizer_hash="not-the-tokenizer-hash",
    )
    with pytest.raises(ValueError, match="tokenizer hash"):
        train(model_path=mismatched_hash_checkpoint, data_path=train_path,
              val_data_path=val_path, output_dir=tmp_path / "candidate-hash", steps=1)


def test_scratch_training_rejects_tampered_dataset_tokenizer(tmp_path, monkeypatch):
    train_path = tmp_path / "train.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_hash = _write_tokenizer(tokenizer_path)
    _write_dataset(train_path, "train", ["train-a"], tokenizer_path, tokenizer_hash)
    tokenizer_path.write_text("changed after dataset preparation", encoding="utf-8")
    monkeypatch.setattr("ml.training.train_loop.DEVICE", torch.device("cpu"))

    with pytest.raises(ValueError, match="tokenizer fingerprint does not match"):
        train(data_path=train_path, output_dir=tmp_path / "candidate", steps=1)

    assert not (tmp_path / "candidate").exists()
