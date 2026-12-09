#!/usr/bin/env python3
"""Checkpoint evaluation (ASCEND-5 corrected): perplexity on a real held-out
set with token-weighted loss, *exact* tokenizer round-trip, and load
equivalence. Missing data is a hard failure — the previous version
silently substituted zero-token dummy samples and passed round-trip on
any non-empty decode; both defects are fixed here."""
from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path
from typing import Any

import torch

from ml.evaluation.coherence import evaluate_coherence_suite, pass_coherence_gate
from ml.path_utils import resolve_portable_path
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint


def _load_samples(data_path: Path):
    with Path(data_path).open("rb") as fh:
        payload = pickle.load(fh)
    samples = payload["samples"] if isinstance(payload, dict) else payload
    if not samples:
        raise ValueError(f"{data_path} contains no samples — refusing to evaluate on nothing")
    return samples


def _parse_simple_thresholds(text: str) -> dict[str, float]:
    """Parse threshold key: value pairs without requiring PyYAML."""
    thresholds: dict[str, float] = {}
    in_thresholds = False
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.strip() == "thresholds:":
            in_thresholds = True
            continue
        if in_thresholds and not raw_line.startswith((" ", "\t")):
            in_thresholds = False
        if not in_thresholds:
            continue
        if ":" not in line:
            continue
        key, value = line.strip().split(":", 1)
        thresholds[key.strip()] = float(value.strip())
    return thresholds


def _load_gate_config(path: Path | None) -> dict[str, Any]:
    defaults = {
        "min_readable_fraction": 0.55,
        "max_eos_spam_fraction": 0.35,
        "max_mean_repetition": 0.55,
        "min_mean_length": 4.0,
        "max_mean_eos_probability": 0.85,
    }
    default = Path("ml/model_quality_gate/coherence_chat_gate.yaml")
    gate_path = path or default
    if not gate_path.exists():
        return defaults
    if gate_path.suffix == ".json":
        data = json.loads(gate_path.read_text(encoding="utf-8"))
        thresholds = data.get("thresholds", data)
    else:
        thresholds = _parse_simple_thresholds(gate_path.read_text(encoding="utf-8"))
    return {
        "min_readable_fraction": float(thresholds.get("min_readable_fraction", defaults["min_readable_fraction"])),
        "max_eos_spam_fraction": float(thresholds.get("max_eos_spam_fraction", defaults["max_eos_spam_fraction"])),
        "max_mean_repetition": float(thresholds.get("max_mean_repetition", defaults["max_mean_repetition"])),
        "min_mean_length": float(thresholds.get("min_mean_length", defaults["min_mean_length"])),
        "max_mean_eos_probability": float(
            thresholds.get("max_mean_eos_probability", defaults["max_mean_eos_probability"])
        ),
    }


def evaluate_checkpoint(
    checkpoint_path: Path,
    tokenizer_path: Path | None = None,
    data_path: Path | None = None,
    *,
    gate_config_path: Path | None = None,
    max_new_tokens: int = 40,
    seed: int = 42,
    max_samples: int = 64,
) -> dict[str, Any]:
    model, state, config = load_checkpoint(checkpoint_path)
    checkpoint_tokenizer = state.get("tokenizer_path")
    if checkpoint_tokenizer:
        checkpoint_tokenizer = resolve_portable_path(checkpoint_tokenizer)
        if tokenizer_path is not None and resolve_portable_path(tokenizer_path).resolve() != checkpoint_tokenizer.resolve():
            raise ValueError("Requested tokenizer does not match checkpoint tokenizer")
        tokenizer_path = checkpoint_tokenizer
    if tokenizer_path is None:
        raise ValueError("No tokenizer path supplied or recorded in the checkpoint")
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
            batch_x, batch_y = batch_x.to(config.device), batch_y.to(config.device)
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

    coherence = evaluate_coherence_suite(
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    thresholds = _load_gate_config(gate_config_path)
    gate_pass, gate_failures = pass_coherence_gate(coherence, **thresholds)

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
        "model_params_estimated": model.param_estimate_,
        "coherence": coherence,
        "coherence_gate_pass": gate_pass,
        "coherence_gate_failures": gate_failures,
        "coherence_gate_thresholds": thresholds,
        "promotable_to_chat": False,
        "promotion_blocker": "coherence heuristics do not establish instruction-following quality; held-out evaluation required",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--gate-config", type=Path, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/evaluation_result.json"))
    args = parser.parse_args()
    result = evaluate_checkpoint(
        args.checkpoint,
        args.tokenizer,
        args.data,
        gate_config_path=args.gate_config,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Drop bulky per-prompt full_text for default console; keep in JSON
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"promotable_to_chat: {result['promotable_to_chat']}")
    print(f"coherence_gate_pass: {result['coherence_gate_pass']}")
    if result["coherence_gate_failures"]:
        for failure in result["coherence_gate_failures"]:
            print(f"  fail: {failure}")
    print(f"readable_fraction: {result['coherence']['readable_fraction']:.3f}")
    print(f"wrote: {args.output}")
