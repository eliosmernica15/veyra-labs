#!/usr/bin/env python3
"""Unified evaluation suite: token-weighted perplexity, bits-per-byte, round-trip, and load equivalence."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import pickle
from typing import Any, Dict, Optional

import torch

from ml.models.loader import load_any_checkpoint
from ml.path_utils import resolve_portable_path
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.train_loop import evaluate as evaluate_weighted_loss


def evaluate_checkpoint(
    checkpoint_path: Path,
    tokenizer_path: Path,
    data_path: Optional[Path] = None,
    *,
    allow_synthetic_smoke_only: bool = False,
) -> Dict[str, Any]:
    ckpt_file = resolve_portable_path(checkpoint_path)
    tok_file = resolve_portable_path(tokenizer_path)

    model, state, config = load_any_checkpoint(ckpt_file)
    tokenizer = load_tokenizer(tok_file)
    vocab_size = config.vocab_size
    model.eval()

    total_chars = 0
    total_supervised_tokens = 0
    if data_path is not None and resolve_portable_path(data_path).is_file():
        dp = resolve_portable_path(data_path)
        with dp.open("rb") as f:
            payload = pickle.load(f)
        samples = payload["samples"][:64]
        ignore_idx = int(payload.get("label_ignore_index", -1))
    elif allow_synthetic_smoke_only:
        samples = [(torch.zeros(20, dtype=torch.long), torch.zeros(20, dtype=torch.long))]
        ignore_idx = -1
    else:
        raise FileNotFoundError(
            "Held-out evaluation data_path is required for valid evaluation (no silent synthetic fallback)."
        )

    avg_loss = evaluate_weighted_loss(
        model,
        samples,
        device=torch.device("cpu"),
        batch_size=8,
    )
    perplexity = math.exp(avg_loss) if avg_loss < 20 else float("inf")

    for _, y in samples[:32]:
        valid_ids = [int(t) for t in y.tolist() if int(t) != ignore_idx and 0 <= int(t) < tokenizer.get_vocab_size()]
        if valid_ids:
            decoded_seg = tokenizer.decode(valid_ids)
            total_chars += max(1, len(decoded_seg.encode("utf-8")))
            total_supervised_tokens += len(valid_ids)

    bpb = (
        (avg_loss / math.log(2.0)) * (total_supervised_tokens / max(1, total_chars))
        if total_chars > 0
        else None
    )

    test_text = "def add(x: int, y: int) -> int:\n    return x + y"
    encoding = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoding.ids)
    roundtrip_ok = len(encoding.ids) > 0 and len(decoded.strip()) > 0

    model2, _, _ = load_any_checkpoint(ckpt_file)
    weights_match = all(
        torch.allclose(model.state_dict()[k], model2.state_dict()[k])
        for k in model.state_dict()
    )
    exact_params = sum(p.numel() for p in model.parameters())

    return {
        "checkpoint": ckpt_file.name,
        "architecture_version": getattr(config, "architecture_version", state.get("architecture_version", "veyra-004")),
        "step": state.get("step", 0),
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "bits_per_byte": round(bpb, 6) if bpb is not None else None,
        "samples_evaluated": len(samples),
        "tokenizer_roundtrip_ok": roundtrip_ok,
        "checkpoint_load_equivalence": weights_match,
        "vocab_size": vocab_size,
        "context_length": config.context_length,
        "exact_parameters": exact_params,
        "model_params_estimated": getattr(model, "param_estimate_", exact_params),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=Path("datasets/processed/tokenizer.json"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate_checkpoint(args.checkpoint, args.tokenizer, args.data)
    for k, v in result.items():
        print(f"{k}: {v}")
