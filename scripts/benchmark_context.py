#!/usr/bin/env python3
"""Measure actual full-sequence forward passes for a local Veyra checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from tokenizers import Tokenizer

if __package__ in {None, ""}:
    repository_root = str(Path(__file__).resolve().parents[1])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

from ml.tokenizer.artifacts import load_tokenizer_release, sha256_file
from ml.tokenizer.train_tokenizer import load_tokenizer
from ml.training.checkpoint import load_checkpoint


def load_checkpoint_tokenizer(
    path: Path,
    checkpoint_state: dict[str, Any],
    *,
    allow_unverified: bool = False,
) -> tuple[Tokenizer, str]:
    expected_fingerprint = checkpoint_state.get("tokenizer_sha256")
    tokenizer_path = path.resolve()
    artifact_path = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    manifest_root = tokenizer_path if tokenizer_path.is_dir() else tokenizer_path.parent
    manifest_path = manifest_root / "manifest.json"

    if manifest_path.is_file():
        tokenizer, manifest = load_tokenizer_release(
            manifest_root,
            expected_fingerprint=expected_fingerprint,
        )
        if artifact_path.resolve() != (manifest_root / manifest["artifact"]).resolve():
            raise ValueError("Selected tokenizer path does not match the release artifact")
        expected_manifest_fingerprint = checkpoint_state.get("tokenizer_manifest_sha256")
        if (
            expected_manifest_fingerprint
            and sha256_file(manifest_path) != expected_manifest_fingerprint
        ):
            raise ValueError("Tokenizer release manifest does not match the checkpoint")
        return tokenizer, manifest["sha256"]

    if not artifact_path.is_file():
        raise FileNotFoundError(f"Tokenizer artifact not found: {artifact_path}")
    actual_fingerprint = sha256_file(artifact_path)
    if expected_fingerprint:
        if actual_fingerprint != expected_fingerprint:
            raise ValueError("Tokenizer fingerprint does not match the checkpoint")
    elif not allow_unverified:
        raise ValueError(
            "Checkpoint tokenizer identity is unverified; pass --allow-unverified-tokenizer "
            "to benchmark this historical pairing"
        )
    return load_tokenizer(artifact_path), actual_fingerprint


def make_input_ids(tokenizer: Tokenizer, length: int) -> list[int]:
    if length <= 0:
        raise ValueError("Benchmark lengths must be positive")
    seed_ids = tokenizer.encode(" Veyra context benchmark", add_special_tokens=False).ids
    if not seed_ids:
        raise ValueError("Tokenizer produced no IDs for the benchmark seed text")
    repeats = (length + len(seed_ids) - 1) // len(seed_ids)
    return (seed_ids * repeats)[:length]


def benchmark_length(model: torch.nn.Module, input_ids: list[int]) -> dict[str, Any]:
    device = next(model.parameters()).device
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(tokens)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if not isinstance(logits, torch.Tensor) or logits.shape[:2] != tokens.shape:
        raise RuntimeError("Model did not return logits for every requested input token")
    result = {
        "input_tokens": len(input_ids),
        "processed_tokens": int(logits.shape[1]),
        "elapsed_seconds": elapsed,
        "device": str(device),
        "peak_cuda_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
    }
    del logits, tokens
    return result


def run_benchmarks(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    lengths: list[int],
    *,
    max_tokens: int,
) -> list[dict[str, Any]]:
    context_limit = model.config.context_length
    for length in lengths:
        if length > context_limit:
            raise ValueError(
                f"Requested benchmark length {length} exceeds checkpoint context {context_limit}"
            )
        if length > max_tokens:
            raise ValueError(
                f"Requested benchmark length {length} exceeds safety cap {max_tokens}"
            )
    model.eval()
    results = []
    for length in lengths:
        results.append(benchmark_length(model, make_input_ids(tokenizer, length)))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Safety cap for each measured sequence length",
    )
    parser.add_argument(
        "--allow-unverified-tokenizer",
        action="store_true",
        help="Explicitly allow a historical checkpoint/tokenizer pairing without a fingerprint",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")

    model, state, config = load_checkpoint(args.checkpoint)
    tokenizer, tokenizer_fingerprint = load_checkpoint_tokenizer(
        args.tokenizer,
        state,
        allow_unverified=args.allow_unverified_tokenizer,
    )
    if tokenizer.get_vocab_size() != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match the checkpoint")
    lengths = args.lengths or sorted(
        {min(candidate, config.context_length) for candidate in (128, 256, 512)}
    )
    results = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "tokenizer_sha256": tokenizer_fingerprint,
        "tokenizer_identity": (
            "sha256_verified" if state.get("tokenizer_sha256") else "unverified"
        ),
        "context_limit": config.context_length,
        "native_context_claim": "measured_forward_pass_only",
        "results": run_benchmarks(model, tokenizer, lengths, max_tokens=args.max_tokens),
    }
    serialized = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
