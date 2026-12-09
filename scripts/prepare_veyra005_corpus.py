#!/usr/bin/env python3
"""Prepare Veyra-005 licensed pretrain splits at context_length=2048.

Keeps tokenizer_veyra004.json unless --retrain-tokenizer is passed after saturation review.
Requires a rights-reviewed manifest with real source files on disk (CPython docs tree, etc.).
No synthetic production fallback.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ml.data.prepare_licensed_corpus import prepare_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        action="append",
        required=True,
        help="Licensed corpus manifest (repeat to merge sources)",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("datasets/processed/tokenizer_veyra004.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/processed/licensed_ctx2048_seed42"),
    )
    parser.add_argument("--context-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-train-tokens", type=int, default=100_000)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fixture mode: disable production token floor",
    )
    args = parser.parse_args()
    manifests = list(args.manifest)
    paths = prepare_corpus(
        manifests[0],
        args.tokenizer,
        args.output_dir,
        context_length=args.context_length,
        seed=args.seed,
        production=not args.smoke,
        min_train_tokens=args.min_train_tokens,
        extra_manifests=manifests[1:] or None,
    )
    for split, path in paths.items():
        print(f"{split}: {path}")


if __name__ == "__main__":
    main()
