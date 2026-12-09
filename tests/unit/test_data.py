#!/usr/bin/env python3
"""Data pipeline tests: provenance, preparation, validation."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch


def test_dataset_readme_exists():
    assert Path("datasets/README.md").exists()


def test_dataset_documentation_exists():
    assert Path("docs/DATASETS.md").exists()


def test_raw_sample_exists():
    assert Path("datasets/raw/sample.txt").exists()
    text = Path("datasets/raw/sample.txt").read_text()
    assert len(text) > 0


def test_tokenizer_exists():
    assert Path("datasets/processed/tokenizer.json").exists()


def test_data_preparation_uses_weights_only_dataset_format(tmp_path):
    from ml.data.prepare import prepare_dataset
    from ml.data.serialization import load_dataset

    output_path = tmp_path / "train.pt"
    prepare_dataset(
        Path("datasets/raw/sample.txt"),
        Path("datasets/processed/tokenizer.json"),
        output_path,
        max_samples=8,
        smoke_test=True,
    )
    original = load_dataset(output_path)

    assert "samples" in original
    assert len(original["samples"]) > 0
    assert "tokenizer_path" in original
    from ml.tokenizer.train_tokenizer import load_tokenizer
    from ml.path_utils import resolve_portable_path
    tokenizer_path = resolve_portable_path(
        original.get("tokenizer_path", "datasets/processed/tokenizer.json")
    )
    tok = load_tokenizer(tokenizer_path)
    vocab_size = tok.get_vocab_size()
    assert vocab_size == original.get("vocab_size", vocab_size)


def test_synthetic_smoke_data_requires_explicit_opt_in(tmp_path):
    from ml.data.prepare import prepare_dataset
    from ml.data.serialization import load_dataset

    raw_path = tmp_path / "short.txt"
    raw_path.write_text("too little source text", encoding="utf-8")
    tokenizer_path = Path("datasets/processed/tokenizer.json")
    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"

    with pytest.raises(ValueError, match="smoke_test=True"):
        prepare_dataset(raw_path, tokenizer_path, train_path, val_path)

    prepare_dataset(raw_path, tokenizer_path, train_path, val_path, max_samples=2, smoke_test=True)
    train_data = load_dataset(train_path)
    assert train_data["synthetic_smoke_test"] is True
    assert train_data["source"] == "synthetic_smoke_test"


def test_checked_in_synthetic_source_requires_explicit_opt_in(tmp_path):
    from ml.data.prepare import prepare_dataset
    from ml.data.serialization import load_dataset

    tokenizer_path = Path("datasets/processed/tokenizer.json")
    train_path = tmp_path / "train.pt"
    raw_path = Path("datasets/raw/sample.txt")

    with pytest.raises(ValueError, match="smoke_test=True"):
        prepare_dataset(raw_path, tokenizer_path, train_path)

    prepare_dataset(raw_path, tokenizer_path, train_path, max_samples=2, smoke_test=True)
    train_data = load_dataset(train_path)
    assert train_data["synthetic_smoke_test"] is True
    assert train_data["source"] == "synthetic_smoke_test"


def test_expanded_synthetic_data_requires_explicit_opt_in(tmp_path):
    from ml.data.prepare_expanded import generate_expanded_dataset
    from ml.data.serialization import load_dataset

    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"

    with pytest.raises(ValueError, match="smoke_test=True"):
        generate_expanded_dataset(train_path, val_path, target_train=2, target_val=1)

    generate_expanded_dataset(
        train_path, val_path, target_train=2, target_val=1, smoke_test=True,
    )
    train_data = load_dataset(train_path)
    assert train_data["synthetic_smoke_test"] is True
    assert train_data["source"] == "synthetic_smoke_test"
    assert train_data["deduped"] is False


def test_expanded_synthetic_encoding_is_hash_seed_independent():
    code = (
        "from ml.data.prepare_expanded import rough_encode; "
        "print(rough_encode('hello world', vocab_size=128, seq_len=8).tolist())"
    )
    outputs = []
    for seed in ("1", "2"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = seed
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            check=True,
            env=environment,
            text=True,
        )
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]


def test_expanded_instruction_examples_use_response_only_next_token_targets():
    from ml.data.prepare_expanded import _rough_token_ids, build_example

    instruction = "hi there"
    answer = "safe answer"
    inputs, targets = build_example(instruction, answer, vocab_size=128, seq_len=8)
    prompt_ids = _rough_token_ids(instruction, vocab_size=128)
    answer_ids = _rough_token_ids(answer, vocab_size=128)

    assert inputs[:len(prompt_ids)].tolist() == prompt_ids
    assert targets[:len(prompt_ids) - 1].tolist() == [-1] * (len(prompt_ids) - 1)
    assert targets[len(prompt_ids) - 1].item() == answer_ids[0]
    eos_target_index = len(prompt_ids) + len(answer_ids) - 1
    assert targets[eos_target_index].item() == 1
    assert torch.all(targets[eos_target_index + 1:] == -1)
