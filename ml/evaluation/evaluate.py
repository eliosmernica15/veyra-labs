#!/usr/bin/env python3
"""Evaluate a checkpoint on a separately manifested validation or test split."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

from ml.data.serialization import load_dataset
from ml.models.transformer import VeyraPrime
from ml.training.checkpoint import load_checkpoint
from ml.training.train_loop import _validate_samples, evaluate
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.path_utils import resolve_portable_path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _document_hashes(dataset: dict) -> set[str]:
    documents = dataset.get("documents")
    if not isinstance(documents, list):
        return set()
    return {
        document["normalized_content_sha256"]
        for document in documents
        if isinstance(document, dict)
        and isinstance(document.get("normalized_content_sha256"), str)
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    tokenizer_path: Path,
    data_path: Path | None = None,
) -> dict:
    if data_path is None:
        raise ValueError("A separate manifested validation or test dataset is required")
    if not data_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset does not exist: {data_path}")

    model, state, config = load_checkpoint(checkpoint_path)
    checkpoint_tokenizer = state.get("tokenizer_path")
    if not checkpoint_tokenizer:
        raise ValueError("Checkpoint does not identify its tokenizer")
    if resolve_portable_path(checkpoint_tokenizer).resolve() != tokenizer_path.resolve():
        raise ValueError("Tokenizer path does not match the checkpoint")
    checkpoint_tokenizer_hash = state.get("tokenizer_sha256")
    if checkpoint_tokenizer_hash and _sha256_file(tokenizer_path) != checkpoint_tokenizer_hash:
        raise ValueError("Tokenizer file does not match the checkpoint")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the checkpoint")

    dataset = load_dataset(data_path)
    if dataset.get("split") not in {"val", "test"}:
        raise ValueError("Evaluation dataset must declare a 'val' or 'test' split")
    manifest_hash = dataset.get("manifest_sha256")
    if not isinstance(manifest_hash, str) or not manifest_hash:
        raise ValueError("Evaluation dataset must include a manifest_sha256")

    training_manifest = state.get("dataset_manifest_sha256")
    if not training_manifest:
        raise ValueError("Checkpoint lacks training-manifest provenance; held-out evaluation cannot be verified")
    if manifest_hash == training_manifest:
        raise ValueError("Evaluation and training datasets share the same manifest")

    dataset_file_hash = _sha256_file(data_path)
    training_file_hash = state.get("dataset_file_sha256")
    if training_file_hash and dataset_file_hash == training_file_hash:
        raise ValueError("Evaluation dataset is identical to the training dataset")
    training_document_hashes = state.get("training_document_hashes", [])
    if not isinstance(training_document_hashes, list):
        raise ValueError("Checkpoint training-document provenance is invalid")
    overlap = _document_hashes(dataset) & set(training_document_hashes)
    if overlap:
        raise ValueError(f"Evaluation dataset overlaps training data ({len(overlap)} matching documents)")

    if dataset.get("vocab_size") != config.vocab_size:
        raise ValueError("Evaluation dataset vocabulary does not match the checkpoint")
    if dataset.get("context_length") != config.context_length:
        raise ValueError("Evaluation dataset context length does not match the checkpoint")
    dataset_tokenizer_path = dataset.get("tokenizer_path")
    if not dataset_tokenizer_path or (
        resolve_portable_path(dataset_tokenizer_path).resolve() != tokenizer_path.resolve()
    ):
        raise ValueError("Evaluation dataset tokenizer path does not match the checkpoint")
    training_tokenizer_hash = state.get("tokenizer_sha256")
    evaluation_tokenizer_hash = dataset.get("tokenizer_sha256")
    if training_tokenizer_hash and evaluation_tokenizer_hash != training_tokenizer_hash:
        raise ValueError("Evaluation dataset tokenizer does not match the checkpoint")

    samples = dataset["samples"]
    _validate_samples(
        samples,
        path=data_path,
        vocab_size=config.vocab_size,
        context_length=config.context_length,
    )
    model.eval()
    loss = evaluate(model, samples, device=config.device)
    if not math.isfinite(loss) or loss < 0:
        raise ValueError("Evaluation loss must be finite and non-negative")
    perplexity_available = loss < 10
    perplexity = math.exp(loss) if perplexity_available else None

    test_text = "The quick brown fox jumps over the lazy dog."
    encoding = tokenizer.encode(test_text, add_special_tokens=False)
    decoded = tokenizer.decode(encoding.ids, skip_special_tokens=True)
    model2, _, _ = load_checkpoint(checkpoint_path)
    weights_match = all(
        (model.state_dict()[key] == model2.state_dict()[key]).all().item()
        for key in model.state_dict()
    )

    return {
        "checkpoint": checkpoint_path.name,
        "step": state.get("step", 0),
        "split": dataset["split"],
        "dataset_manifest_sha256": manifest_hash,
        "dataset_file_sha256": dataset_file_hash,
        "avg_loss": loss,
        "perplexity": perplexity,
        "perplexity_status": (
            "available" if perplexity_available else "omitted_for_numerical_safety"
        ),
        "samples_evaluated": len(samples),
        "supervised_tokens_evaluated": sum(
            int((targets != -1).sum().item()) for _, targets in samples
        ),
        "tokenizer_roundtrip_exact": decoded == test_text,
        "checkpoint_load_equivalence": weights_match,
        "vocab_size": config.vocab_size,
        "context_length": config.context_length,
        "model_params": model.param_estimate_,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("datasets/processed/tokenizer.json"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.tokenizer, args.data)
    for key, value in result.items():
        print(f"{key}: {value}")
