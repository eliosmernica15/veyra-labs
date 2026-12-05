from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ml.evaluation import evaluate as evaluation
from ml.models.transformer import Config, VeyraPrime


class FixtureTokenizer:
    def get_vocab_size(self):
        return 16

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[1, 2])

    def decode(self, ids, skip_special_tokens=True):
        return "The quick brown fox jumps over the lazy dog."


def _fixture(tmp_path: Path, monkeypatch, *, split="test", manifest="eval-manifest",
             document_hash="eval-document"):
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text("fixture tokenizer", encoding="utf-8")
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    monkeypatch.setattr(evaluation, "load_tokenizer", lambda _path: FixtureTokenizer())

    config = Config(
        vocab_size=16,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=2,
        hidden_dim=32,
        positional_encoding="learned",
    )
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({
        "model_state_dict": VeyraPrime(config).state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "embed_dim": config.embed_dim,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "hidden_dim": config.hidden_dim,
            "positional_encoding": config.positional_encoding,
            "normalization": config.normalization,
            "feed_forward_type": config.feed_forward_type,
            "num_kv_heads": config.num_kv_heads,
            "architecture_version": config.architecture_version,
        },
        "step": 3,
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_hash,
        "dataset_manifest_sha256": "train-manifest",
        "dataset_file_sha256": "train-file-hash",
        "training_document_hashes": ["train-document"],
    }, checkpoint_path)

    data_path = tmp_path / "evaluation.pkl"
    with data_path.open("wb") as output:
        pickle.dump({
            "samples": [(
                torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
                torch.tensor([2, 3, 4, 5, 6, 7, 8, -1]),
            )],
            "split": split,
            "manifest_sha256": manifest,
            "documents": [{"normalized_content_sha256": document_hash}],
            "vocab_size": 16,
            "context_length": 8,
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_sha256": tokenizer_hash,
        }, output)
    return checkpoint_path, tokenizer_path, data_path


def test_evaluation_requires_a_separate_held_out_dataset():
    with pytest.raises(ValueError, match="separate manifested"):
        evaluation.evaluate_checkpoint(Path("missing.pt"), Path("missing.json"))


@pytest.mark.parametrize(
    ("split", "manifest", "document_hash", "error"),
    [
        ("train", "eval-manifest", "eval-document", "val' or 'test"),
        ("test", "train-manifest", "eval-document", "same manifest"),
        ("test", "eval-manifest", "train-document", "overlaps training data"),
    ],
)
def test_evaluation_rejects_non_held_out_data(
    tmp_path, monkeypatch, split, manifest, document_hash, error
):
    checkpoint, tokenizer, data = _fixture(
        tmp_path, monkeypatch, split=split, manifest=manifest,
        document_hash=document_hash,
    )

    with pytest.raises(ValueError, match=error):
        evaluation.evaluate_checkpoint(checkpoint, tokenizer, data)


def test_evaluation_reports_measured_held_out_metrics(tmp_path, monkeypatch):
    checkpoint, tokenizer, data = _fixture(tmp_path, monkeypatch)

    result = evaluation.evaluate_checkpoint(checkpoint, tokenizer, data)

    assert result["split"] == "test"
    assert result["samples_evaluated"] == 1
    assert result["supervised_tokens_evaluated"] == 7
    assert result["avg_loss"] > 0
    assert result["perplexity"] > 1
    assert result["tokenizer_roundtrip_exact"] is True
    assert result["checkpoint_load_equivalence"] is True
