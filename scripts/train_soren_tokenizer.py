#!/usr/bin/env python3
"""Train and publish a Soren tokenizer (WP41, master plan section 7.4).

Usage:
    python scripts/train_soren_tokenizer.py --corpus <file-or-dir> \
        --vocab-size 32768 --release-root artifacts/tokenizers \
        --release-version <optional>

The corpus is a single .txt/.md/.py file or a directory of those files,
repo-local (inside this repository or the system temp directory) only.
Training refuses an empty corpus. The trainer reports the *actual*
vocabulary achieved; if the corpus is too small for the requested size a
warning is printed and the actual size is recorded in the manifest --
32768 is never fabricated. The production 32k tokenizer requires the
licensed Phase-6 corpus; see docs/soren/SOREN_TOKENIZER_TRAINING.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    repository_root = str(Path(__file__).resolve().parents[1])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

from ml.tokenizer.soren_tokenizer import (  # noqa: E402
    check_tokenizer_matches_config,
    train_and_publish_soren_tokenizer,
)

__all__ = ["check_tokenizer_matches_config", "main"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Corpus file (.txt/.md/.py) or directory of .txt/.md/.py files (repo-local only)",
    )
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument(
        "--release-root",
        type=Path,
        default=Path("artifacts/tokenizers"),
        help="Root directory for versioned tokenizer releases",
    )
    parser.add_argument(
        "--release-version",
        help="Release identifier (default: soren-bpe-<actual>-tok<ver>-<corpus-sha12>)",
    )
    args = parser.parse_args(argv)

    try:
        report = train_and_publish_soren_tokenizer(
            args.corpus,
            args.vocab_size,
            release_root=args.release_root,
            release_version=args.release_version,
        )
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    verification = report["verification"]
    print(
        f"Corpus: {report['corpus_file_count']} file(s), "
        f"{report['corpus_chars']} chars, corpus_sha256={report['corpus_sha256']}"
    )
    print(f"Requested vocab size: {report['requested_vocab_size']}")
    print(f"Actual vocab size: {report['actual_vocab_size']}")
    if report["vocab_size_warning"]:
        print(f"WARNING: {report['vocab_size_warning']}")
    print(
        "Round-trip validation: "
        + ("passed" if verification["passed"] else "FAILED")
        + f" ({verification['samples_checked']} samples, "
        f"{verification['vocabulary_size']} vocab)"
    )
    print(f"Special token IDs: {report['special_token_ids']}")
    print(f"tokenizer_sha256: {report['tokenizer_sha256']}")
    print(f"Tokenizer-only release saved to {report['release_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
