#!/usr/bin/env python3
"""Train and load versioned Byte-Level BPE tokenizers (synthetic fallbacks prohibited in production)."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from tokenizers import Tokenizer

from ml.path_utils import resolve_portable_path
from ml.tokenizer.schema import build_versioned_bpe_tokenizer, save_versioned_tokenizer


def train_tokenizer(
    raw_path: Path,
    vocab_size: int = 4096,
    *,
    allow_synthetic_for_testing: bool = False,
) -> Tokenizer:
    resolved = resolve_portable_path(raw_path)
    if resolved.is_file():
        text = resolved.read_text(encoding="utf-8", errors="strict")
    else:
        text = ""

    if len(text.strip()) < 64:
        if not allow_synthetic_for_testing:
            raise ValueError(
                f"Input corpus '{raw_path}' is missing or < 64 characters. "
                "Production tokenizer training refuses silent synthetic data fallbacks."
            )
        text = (
            "The quick brown fox jumps over the lazy dog. " * 30
            + "In science we investigate phenomena through observation and experiment. " * 20
        )

    with tempfile.NamedTemporaryFile(suffix=".txt", mode="w", encoding="utf-8", delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    try:
        tok, _ = build_versioned_bpe_tokenizer([tmp_path], vocab_size=vocab_size, min_frequency=1)
        return tok
    finally:
        tmp_path.unlink(missing_ok=True)


def save_tokenizer(tokenizer: Tokenizer, out_path: Path) -> None:
    resolved_out = Path(str(out_path).replace("\\", "/"))
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(resolved_out))


def load_tokenizer(path: Path | str) -> Tokenizer:
    resolved = resolve_portable_path(path)
    return Tokenizer.from_file(str(resolved))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--output", type=Path, default=Path("datasets/processed/tokenizer_v5.json"))
    args = parser.parse_args()
    tok, meta = build_versioned_bpe_tokenizer([args.raw], vocab_size=args.vocab_size)
    saved = save_versioned_tokenizer(tok, meta, args.output)
    print(f"Tokenizer saved to {args.output} (vocab size: {saved['vocab_size']}, sha256: {saved['tokenizer_sha256']})")
