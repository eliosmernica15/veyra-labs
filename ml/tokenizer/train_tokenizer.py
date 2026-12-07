#!/usr/bin/env python3
"""Train and load versioned Byte-Level BPE tokenizers (synthetic fallbacks prohibited in production)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders

from ml.path_utils import resolve_portable_path

if __package__ in {None, ""}:
    repository_root = str(Path(__file__).resolve().parents[2])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

from ml.tokenizer.artifacts import (
    DEFAULT_VALIDATION_SAMPLES,
    default_tokenizer_version,
    publish_tokenizer_release,
    sha256_file,
)

def train_tokenizer(
    raw_path: Path,
    vocab_size: int = 4096,
    *,
    allow_synthetic_for_testing: bool = False,
) -> Tokenizer:
    special_tokens = ["</s>", "<pad>", "<unk>"]
    initial_alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    minimum_vocab_size = len(initial_alphabet) + len(special_tokens)
    if vocab_size < minimum_vocab_size:
        raise ValueError(
            f"vocab_size must be at least {minimum_vocab_size} to include the full "
            "ByteLevel alphabet and required special tokens"
        )
    resolved = resolve_portable_path(raw_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Tokenizer corpus does not exist: {resolved}")
    text = resolved.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Tokenizer corpus is empty: {resolved}")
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

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = None
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=initial_alphabet,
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
    resolved_out = Path(str(out_path).replace("\\", "/"))
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    if resolved_out.exists():
        raise FileExistsError(f"Refusing to overwrite existing tokenizer: {resolved_out}")
    tokenizer.save(str(resolved_out))


def load_tokenizer(path: Path | str) -> Tokenizer:
    resolved = resolve_portable_path(path)
    return Tokenizer.from_file(str(resolved))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument(
        "--output",
        type=Path,
        help="Save an unmanifested legacy artifact at this path",
    )
    parser.add_argument(
        "--release-version",
        help="Publish an immutable versioned artifact under --release-root",
    )
    parser.add_argument(
        "--release-root",
        type=Path,
        default=Path("artifacts/tokenizers"),
    )
    args = parser.parse_args()
    if args.output is not None and args.release_version:
        parser.error("--output and --release-version cannot be used together")

    tok = train_tokenizer(args.raw, args.vocab_size)
    if args.output is None:
        corpus_sha256 = sha256_file(args.raw)
        with args.raw.open("r", encoding="utf-8") as corpus:
            corpus_sample = corpus.read(4096)
        version = args.release_version or default_tokenizer_version(
            args.vocab_size,
            corpus_sha256,
        )
        release = publish_tokenizer_release(
            tok,
            args.release_root,
            version,
            training_config={
                "corpus_sha256": corpus_sha256,
                "corpus_name": args.raw.name,
                "vocab_size": args.vocab_size,
                "minimum_frequency": 2,
                "initial_alphabet": "sorted ByteLevel alphabet",
            },
            validation_samples=(*DEFAULT_VALIDATION_SAMPLES, corpus_sample),
        )
        print(f"Tokenizer-only release saved to {release}")
    else:
        save_tokenizer(tok, args.output)
        print(f"Tokenizer saved to {args.output} (vocab size: {tok.get_vocab_size()})")
