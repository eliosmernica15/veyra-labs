#!/usr/bin/env python3
"""Train a BPE tokenizer from a local text corpus.

The tokenizer uses the full ByteLevel alphabet so every UTF-8 input round-trips
exactly, plus the ``</s>``, ``<pad>`` and ``<unk>`` special tokens with a fixed
EOS post-processing template.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors, decoders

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

SPECIAL_TOKENS = ("</s>", "<pad>", "<unk>")


def train_tokenizer(
    raw_path: Path,
    vocab_size: int = 4096,
    *,
    allow_synthetic: bool = False,
    allow_synthetic_for_testing: bool | None = None,
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS,
) -> Tokenizer:
    """Train a ByteLevel BPE tokenizer on ``raw_path``.

    ``allow_synthetic_for_testing`` is the documented test-facing alias of
    ``allow_synthetic`` (see docs/TOKENIZER.md). When supplied it takes
    precedence; both spellings enable the synthetic smoke-test fallback only.

    ``special_tokens`` defaults to the legacy WP20 trio
    (``</s>``, ``<pad>``, ``<unk>``) so existing callers are unchanged; the
    Soren 32k pipeline passes all ten chat specials from
    ``ml/tokenizer/schema.py`` in schema order, which assigns them the
    stable IDs 0..9. The legacy trio must always be present.
    """
    if allow_synthetic_for_testing is not None:
        allow_synthetic = allow_synthetic_for_testing

    special_tokens = tuple(special_tokens)
    if len(set(special_tokens)) != len(special_tokens):
        raise ValueError("special_tokens must not contain duplicates")
    missing_legacy = [token for token in SPECIAL_TOKENS if token not in special_tokens]
    if missing_legacy:
        raise ValueError(
            "special_tokens must include the legacy required tokens "
            f"{list(SPECIAL_TOKENS)}; missing {missing_legacy}"
        )

    initial_alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    minimum_vocab_size = len(initial_alphabet) + len(special_tokens)
    if vocab_size < minimum_vocab_size:
        raise ValueError(
            f"vocab_size must be at least {minimum_vocab_size} to include the full "
            "ByteLevel alphabet and required special tokens"
        )
    if not raw_path.is_file():
        raise FileNotFoundError(f"Tokenizer corpus does not exist: {raw_path}")
    text = raw_path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Tokenizer corpus is empty: {raw_path}")
    if len(text) < 200:
        if not allow_synthetic:
            raise ValueError(
                f"Tokenizer training text at {raw_path} is too short ({len(text)} chars). "
                "Provide a real licensed corpus or pass allow_synthetic_for_testing=True "
                "(alias: allow_synthetic=True) for smoke tests only."
            )
        text = (
            "The quick brown fox jumps over the lazy dog. " * 30
            + "In science we investigate phenomena through observation and experiment. " * 20
            + "Machine learning models learn patterns from data using mathematical optimization. " * 15
        )

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=list(special_tokens),
        initial_alphabet=initial_alphabet,
        min_frequency=2,
    )
    tokenizer.train_from_iterator([text], trainer=trainer)
    special_ids = {
        token: tokenizer.token_to_id(token)
        for token in special_tokens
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


def tokenizer_sha256(path: Path) -> str:
    """Content digest of a tokenizer artifact, used for checkpoint binding."""
    return sha256_file(Path(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("datasets/raw/sample.txt"))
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
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Permit synthetic smoke text when raw corpus is too short (non-production only)",
    )
    args = parser.parse_args()
    if args.output is not None and args.release_version:
        parser.error("--output and --release-version cannot be used together")

    tok = train_tokenizer(
        args.raw,
        args.vocab_size,
        allow_synthetic=args.allow_synthetic,
    )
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
