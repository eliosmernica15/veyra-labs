#!/usr/bin/env python3
"""Evaluation suite: perplexity, coherence gate, checkpoint integrity."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from ml.evaluation.coherence import evaluate_coherence_suite, pass_coherence_gate
from ml.path_utils import resolve_portable_path
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint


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


_SAFE_PERPLEXITY_LOSS = 9.0


def evaluate(
    model,
    samples: list,
    *,
    device: torch.device | None = None,
    batch_size: int = 8,
) -> float:
    """Token-weighted mean loss; restores the model's weights and mode."""
    if not samples:
        raise ValueError("Evaluation dataset contains no samples")
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    supervised_tokens = 0
    try:
        with torch.no_grad():
            for offset in range(0, len(samples), batch_size):
                batch = samples[offset:offset + batch_size]
                batch_x = torch.stack([sample[0] for sample in batch])
                batch_y = torch.stack([sample[1] for sample in batch])
                target_count = int((batch_y != -1).sum().item())
                if target_count == 0:
                    continue
                if device is not None:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                loss = model.compute_loss((batch_x, batch_y))
                weighted_loss += float(loss.item()) * target_count
                supervised_tokens += target_count
    finally:
        model.train(was_training)
    if supervised_tokens == 0:
        raise ValueError("Evaluation dataset contains no supervised target tokens")
    return weighted_loss / supervised_tokens


def evaluate_checkpoint(
    checkpoint_path: Path,
    tokenizer_path: Path | None = None,
    data_path: Path | None = None,
    *,
    gate_config_path: Path | None = None,
    max_new_tokens: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    if data_path is None:
        raise ValueError(
            "Evaluation requires a separate manifested held-out dataset (data_path)"
        )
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
        raise ValueError(
            f"Tokenizer vocabulary ({tokenizer.get_vocab_size()}) does not match "
            f"checkpoint vocabulary ({config.vocab_size})"
        )
    model.eval()

    if not data_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {data_path}")
    import pickle
    try:
        payload = torch.load(str(data_path), weights_only=True, map_location="cpu")
    except Exception:
        with data_path.open("rb") as handle:
            payload = pickle.load(handle)
    split = payload.get("split")
    if split not in ("val", "test"):
        raise ValueError(f"Evaluation dataset split must be 'val' or 'test', got {split!r}")
    train_manifest = state.get("dataset_manifest_sha256")
    if payload.get("manifest_sha256") and train_manifest and payload["manifest_sha256"] == train_manifest:
        raise ValueError("Evaluation dataset uses the same manifest as training data")
    training_documents = set(state.get("training_document_hashes") or [])
    evaluation_documents = {
        document.get("normalized_content_sha256")
        for document in payload.get("documents", [])
        if isinstance(document, dict)
    }
    if training_documents & evaluation_documents:
        raise ValueError("Evaluation dataset overlaps training data")

    avg_loss = float("inf")
    perplexity = None
    perplexity_status = "unavailable"
    samples_evaluated = 0
    supervised_tokens_evaluated = 0
    samples = payload.get("samples") or []
    if samples:
        avg_loss = float(evaluate(model, samples))
        if not math.isfinite(avg_loss) or avg_loss < 0:
            raise ValueError("Evaluation loss must be finite and non-negative")
        samples_evaluated = len(samples)
        supervised_tokens_evaluated = sum(int((y != -1).sum().item()) for _, y in samples)
        if avg_loss <= _SAFE_PERPLEXITY_LOSS:
            perplexity = math.exp(avg_loss)
            perplexity_status = "available"
        else:
            perplexity_status = "omitted_for_numerical_safety"

    # Tokenizer round-trip: re-encoding the decoded text must reproduce the IDs.
    test_text = "The quick brown fox jumps over the lazy dog."
    encoding = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoding.ids)
    roundtrip_ok = tokenizer.encode(decoded).ids == encoding.ids

    # Checkpoint load equivalence
    model2, _, _ = load_checkpoint(checkpoint_path)
    weights_match = all(
        torch.allclose(model.state_dict()[k], model2.state_dict()[k])
        for k in model.state_dict()
    )

    coherence = evaluate_coherence_suite(
        model,
        tokenizer,
        max_new_tokens=max_new_tokens,
        seed=seed,
    )
    thresholds = _load_gate_config(gate_config_path)
    gate_pass, gate_failures = pass_coherence_gate(coherence, **thresholds)

    return {
        "checkpoint": str(checkpoint_path.name),
        "checkpoint_path": str(checkpoint_path),
        "step": state.get("step", 0),
        "architecture": getattr(config, "architecture", None)
        or getattr(config, "architecture_version", "unknown"),
        "split": split,
        "avg_loss": avg_loss,
        "perplexity": perplexity,
        "perplexity_status": perplexity_status,
        "samples_evaluated": samples_evaluated,
        "supervised_tokens_evaluated": supervised_tokens_evaluated,
        "tokenizer_roundtrip_ok": roundtrip_ok,
        "tokenizer_roundtrip_exact": roundtrip_ok,
        "checkpoint_load_equivalence": weights_match,
        "vocab_size": config.vocab_size,
        "context_length": config.context_length,
        "model_params_estimated": model.param_estimate_,
        "coherence": coherence,
        "coherence_gate_pass": gate_pass,
        "coherence_gate_failures": gate_failures,
        "coherence_gate_thresholds": thresholds,
        "promotable_to_chat": bool(
            gate_pass and roundtrip_ok and weights_match
        ),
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
