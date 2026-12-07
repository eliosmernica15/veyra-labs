#!/usr/bin/env python3
"""Data preparation pipeline: load raw text, split, tokenize, save batches.
Phase 7: train/val split + dataset version metadata."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import torch
from ml.data.serialization import save_dataset
from ml.tokenizer.artifacts import load_tokenizer_release
from ml.tokenizer.train_tokenizer import load_tokenizer

def prepare_dataset(
    raw_path: Path,
    tokenizer_path: Path,
    out_path: Path,
    val_path: Path = None,
    max_samples: int = 500,
    smoke_test: bool = False,
    *,
    allow_synthetic_for_testing: bool = False,
):
    from ml.path_utils import resolve_portable_path
    resolved_raw = resolve_portable_path(raw_path)
    resolved_tokenizer = resolve_portable_path(tokenizer_path)
    tokenizer_sha256 = hashlib.sha256(resolved_tokenizer.read_bytes()).hexdigest()
    tokenizer_manifest_path = resolved_tokenizer.parent / "manifest.json"
    tokenizer_manifest_sha256 = None
    tokenizer_release_version = None
    if tokenizer_manifest_path.is_file():
        manifest_bytes = tokenizer_manifest_path.read_bytes()
        tokenizer, tokenizer_manifest = load_tokenizer_release(
            resolved_tokenizer.parent,
            expected_fingerprint=tokenizer_sha256,
        )
        tokenizer_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        tokenizer_release_version = tokenizer_manifest.get("tokenizer_version")
    else:
        tokenizer = load_tokenizer(resolved_tokenizer)
    vocab_size = tokenizer.get_vocab_size()
    text = resolved_raw.read_text(encoding="utf-8", errors="ignore") if resolved_raw.is_file() else ""
    builtin_synthetic_source = (
        resolved_raw.resolve() == Path("datasets/raw/sample.txt").resolve()
    )
    synthetic_smoke_test = builtin_synthetic_source or len(text) < 200
    if synthetic_smoke_test and not smoke_test and not allow_synthetic_for_testing:
        raise ValueError(
            f"{raw_path} is synthetic smoke-test input or contains fewer than "
            "200 characters; pass smoke_test=True to use it"
        )
    if len(text) < 200:
        if not (smoke_test or allow_synthetic_for_testing):
            raise ValueError(
                f"Input corpus {raw_path} has fewer than 200 characters; production workflows forbid silent synthetic fallbacks."
            )
        text = (
            "The quick brown fox jumps over the lazy dog. " * 30
            + "Science is the pursuit of knowledge through observation and reasoning. " * 20
        )
    encoding = tokenizer.encode(text)
    ids = encoding.ids
    chunk_len = 128
    samples = []
    step = chunk_len // 2
    for i in range(0, max(0, len(ids) - chunk_len - 1), step):
        chunk = ids[i:i + chunk_len + 1]
        if len(chunk) < chunk_len + 1:
            break
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        samples.append((x, y))
        if len(samples) >= max_samples:
            break
    # Train/val split (90/10) for Phase 7 reproducibility
    split_idx = int(len(samples) * 0.9)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:] if val_path else []
    save_dataset({"samples": train_samples, "tokenizer_path": str(tokenizer_path),
                  "tokenizer_sha256": tokenizer_sha256,
                  "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
                  "tokenizer_release_version": tokenizer_release_version,
                  "vocab_size": vocab_size, "dataset_version": "v1.0-phase7",
                  "split": "train", "total_samples": len(samples),
                  "source": "synthetic_smoke_test" if synthetic_smoke_test else str(raw_path),
                  "synthetic_smoke_test": synthetic_smoke_test}, out_path)
    if val_path:
        save_dataset({"samples": val_samples, "tokenizer_path": str(tokenizer_path),
                      "tokenizer_sha256": tokenizer_sha256,
                      "tokenizer_manifest_sha256": tokenizer_manifest_sha256,
                      "tokenizer_release_version": tokenizer_release_version,
                      "vocab_size": vocab_size, "dataset_version": "v1.0-phase7",
                      "split": "val", "total_samples": len(samples),
                      "source": "synthetic_smoke_test" if synthetic_smoke_test else str(raw_path),
                      "synthetic_smoke_test": synthetic_smoke_test}, val_path)
    print(f"Prepared {len(train_samples)} train, {len(val_samples)} val -> {out_path} (vocab_size={vocab_size})")
    return train_samples

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("datasets/raw/sample.txt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("datasets/processed/tokenizer.json"))
    parser.add_argument("--output", type=Path, default=Path("datasets/processed/train.pt"))
    parser.add_argument("--val-output", type=Path, default=Path("datasets/processed/val.pt"))
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="allow synthetic smoke-test text when the input contains fewer than 200 characters",
    )
    args = parser.parse_args()
    prepare_dataset(
        args.raw, args.tokenizer, args.output, args.val_output, args.max_samples,
        smoke_test=args.smoke_test,
    )
