#!/usr/bin/env python3
"""Build response-masked chat SFT splits from a provenance JSONL file."""
from __future__ import annotations

import argparse
from pathlib import Path

from ml.instruction_tuning.prepare_instruction_data import prepare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasets/raw/chat_sft_seed.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("datasets/processed/tokenizer_veyra004.json"))
    parser.add_argument("--train-out", type=Path, default=Path("datasets/processed/chat_sft_train.pkl"))
    parser.add_argument("--val-out", type=Path, default=Path("datasets/processed/chat_sft_val.pkl"))
    parser.add_argument("--test-out", type=Path, default=Path("datasets/processed/chat_sft_test.pkl"))
    parser.add_argument("--context-length", type=int, default=512,
                        help="Must match the parent checkpoint context_length")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paths = prepare(
        args.input,
        args.train_out,
        tokenizer_path=args.tokenizer,
        val_output_path=args.val_out,
        test_output_path=args.test_out,
        context_length=args.context_length,
        seed=args.seed,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
