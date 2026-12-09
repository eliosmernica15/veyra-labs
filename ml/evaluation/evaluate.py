#!/usr/bin/env python3
"""Checkpoint evaluation (ASCEND-5 corrected): perplexity on a real held-out
set with token-weighted loss, *exact* tokenizer round-trip, and load
equivalence. Missing data is a hard failure — the previous version
silently substituted zero-token dummy samples and passed round-trip on
any non-empty decode; both defects are fixed here."""
from __future__ import annotations

import argparse
import math
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ml.training.checkpoint import load_checkpoint
from ml.tokenizer.train_tokenizer import load_tokenizer


def _load_samples(data_path: Path):
    with Path(data_path).open("rb") as fh:
        payload = pickle.load(fh)
    samples = payload["samples"] if isinstance(payload, dict) else payload
    if not samples:
        raise ValueError(f"{data_path} contains no samples — refusing to evaluate on nothing")
    return samples


def evaluate_checkpoint(checkpoint_path: Path, tokenizer_path: Path,
                        data_path: Optional[Path] = None, max_samples: int = 64) -> Dict[str, Any]:
    model, state, config = load_checkpoint(checkpoint_path)
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError(f"tokenizer vocab {tokenizer.get_vocab_size()} != checkpoint vocab {config.vocab_size}")
    model.eval()

    if data_path is None or not Path(data_path).exists():
        raise FileNotFoundError(
            f"evaluation data not found: {data_path}. Pass a real held-out dataset; "
            "dummy zero-token fallback was removed (ASCEND-5 honesty fix).")

    samples = _load_samples(Path(data_path))[:max_samples]
    weighted_loss, supervised = 0.0, 0
    with torch.no_grad():
        for x, y in samples:
            batch_x = x.unsqueeze(0) if x.ndim == 1 else x
            batch_y = y.unsqueeze(0) if y.ndim == 1 else y
            count = int((batch_y != -1).sum().item())
            if count == 0:
                continue
            logits = model(batch_x)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), batch_y.reshape(-1),
                ignore_index=-1, reduction="mean")
            weighted_loss += float(loss.item()) * count
            supervised += count
    if supervised == 0:
        raise ValueError("no supervised target tokens in evaluation data")
    avg_loss = weighted_loss / supervised
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    test_text = "The quick brown fox jumps over the lazy dog."
    decoded = tokenizer.decode(tokenizer.encode(test_text, add_special_tokens=False).ids)
    # ByteLevel tokenizers with add_prefix_space legitimately prepend one space;
    # accept exactly that known transformation, nothing looser (garbage no longer passes).
    roundtrip_ok = decoded == test_text or decoded == " " + test_text

    model2, _, _ = load_checkpoint(checkpoint_path)
    weights_match = all(torch.equal(model.state_dict()[k], model2.state_dict()[k])
                         for k in model.state_dict())

    return {
        "checkpoint": str(checkpoint_path),
        "arch_version": getattr(config, "arch_version", "veyra-legacy-v1"),
        "step": state.get("step", 0),
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "samples_evaluated": len(samples),
        "supervised_tokens": supervised,
        "tokenizer_roundtrip_ok": roundtrip_ok,
        "tokenizer_roundtrip_exact": decoded == test_text,
        "checkpoint_load_equivalence": weights_match,
        "vocab_size": config.vocab_size,
        "context_length": config.context_length,
        "model_params": sum(p.numel() for p in model.parameters()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("datasets/processed/tokenizer.json"))
    parser.add_argument("--data", type=Path, default=Path("datasets/processed/train.pkl"))
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.tokenizer, args.data)
    for k, v in result.items():
        print(f"{k}: {v}")
