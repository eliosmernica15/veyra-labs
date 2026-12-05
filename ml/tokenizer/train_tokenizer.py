#!/usr/bin/env python3
"""Train a BPE tokenizer from a local text corpus."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders


def train_tokenizer(raw_path: Path, vocab_size: int = 4096) -> Tokenizer:
    if vocab_size < 3:
        raise ValueError("vocab_size must accommodate the three required special tokens")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Tokenizer corpus does not exist: {raw_path}")
    text = raw_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Tokenizer corpus is empty: {raw_path}")

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = None
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["</s>", "<pad>", "<unk>"],
        min_frequency=2,
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    special_ids = {
        token: tokenizer.token_to_id(token)
        for token in ("</s>", "<pad>", "<unk>")
    }
    if any(token_id is None for token_id in special_ids.values()):
        raise RuntimeError("Tokenizer training failed to register all required special tokens")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A </s>",
        pair="$A </s> $B </s>",
        special_tokens=[(token, token_id) for token, token_id in special_ids.items()],
    )
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing tokenizer: {out_path}")
    tokenizer.save(str(out_path))


def load_tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("datasets/raw/sample.txt"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("datasets/processed/tokenizer_v2.json"))
    args = parser.parse_args()
    tok = train_tokenizer(args.raw, args.vocab_size)
    save_tokenizer(tok, args.output)
    print(f"Tokenizer saved to {args.output} (vocab size: {tok.get_vocab_size()})")
