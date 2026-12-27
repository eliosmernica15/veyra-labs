#!/usr/bin/env python3
"""Train the production 32k Soren tokenizer from a streamed licensed slice (WP51).

Usage:
    # Dry-run (default): prints the exact plan and streams nothing.
    python scripts/train_prod_tokenizer.py \
        --source cosmopedia-web-samples-v2 \
        --license-review-ref <recorded-review-ref>

    # Execute: stream a capped slice and train/publish a release.
    python scripts/train_prod_tokenizer.py \
        --source cosmopedia-web-samples-v2 \
        --max-mb 200 --vocab-size 32768 \
        --release-root artifacts/tokenizers \
        --license-review-ref <recorded-review-ref> \
        --execute

``--source`` is a key of the WP49 catalog (``ml/data/corpus_sources.py``).
``--license-review-ref`` is required on every run (dry-run included) and is
recorded verbatim in the published manifest; catalog entries are
license-*unverified*, so this flag records a human review, it does not
replace one. Streaming (``datasets.load_dataset(..., streaming=True,
revision=<pinned catalog revision>)``) happens *only* under ``--execute``.

The reported vocab is the *actual* size achieved on the streamed slice
(requested 32768 may not be reachable); it is never padded to 32768.
Tokenizer artifacts are gitignored (``artifacts/tokenizers/``) -- the
dispatch workflow uploads the release dir to HF instead.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Iterator, Mapping

if __package__ in {None, ""}:
    repository_root = str(Path(__file__).resolve().parents[1])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

from ml.data.corpus_sources import CorpusSource, get_source  # noqa: E402
from ml.tokenizer.artifacts import SOREN_SPECIAL_TOKENS  # noqa: E402
from ml.tokenizer.streaming_train import train_tokenizer_from_stream  # noqa: E402

__all__ = ["iter_source_texts", "main"]


def iter_source_texts(source: CorpusSource, records: Iterable[Any]) -> Iterator[str]:
    """Yield training texts from raw source records (strings or mappings).

    For mappings, every non-empty string field in ``source.text_fields`` is
    joined with a blank line in field order, so a single-field source (the
    common ``("text",)`` case) yields the field verbatim. Records with no
    usable text are skipped.
    """
    for record in records:
        if isinstance(record, str):
            if record.strip():
                yield record
            continue
        if isinstance(record, Mapping):
            parts = [
                value
                for field in source.text_fields
                if isinstance((value := record.get(field)), str) and value.strip()
            ]
            if parts:
                yield "\n\n".join(parts)


def _iter_split_records(loaded: Any, source: CorpusSource) -> Iterable[Any]:
    """Accept an ``IterableDataset``/list directly, or a split mapping."""
    if isinstance(loaded, Mapping):
        split = source.split
        if split not in loaded:
            raise ValueError(
                f"streamed dataset has no split {split!r}; choices: {sorted(loaded)}"
            )
        return loaded[split]
    return loaded


def _source_manifest_record(source: CorpusSource) -> dict[str, Any]:
    return {
        "key": source.key,
        "hf_dataset_id": source.hf_dataset_id,
        "revision": source.revision,
        "config": source.config,
        "split": source.split,
        "license": source.license,
        "hf_license_tags": list(source.hf_license_tags),
        "license_verified": False,
        "hub_url": source.hub_url,
    }


def _print_plan(
    source: CorpusSource,
    *,
    max_mb: float,
    vocab_size: int,
    release_root: Path,
    license_review_ref: str,
    execute: bool,
) -> None:
    print(
        f"[plan] source={source.key} hf_dataset={source.hf_dataset_id} "
        f"revision={source.revision} config={source.config} split={source.split} "
        f"license={source.license} license_verified=False"
    )
    print(
        "[plan] tokenizer=ByteLevel-BPE "
        f"requested_vocab_size={vocab_size} "
        f"special_tokens={','.join(SOREN_SPECIAL_TOKENS)}"
    )
    print(
        f"[plan] max_mb={max_mb:g} release_root={release_root} "
        f"license_review_ref={license_review_ref} execute={execute}"
    )


def main(
    argv: list[str] | None = None,
    *,
    load_dataset_fn: Callable[..., Any] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        required=True,
        help="WP49 corpus catalog key (ml/data/corpus_sources.py)",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=200.0,
        help="Cap on the streamed corpus slice in MiB (default: 200)",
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
    parser.add_argument(
        "--license-review-ref",
        default="",
        help="REQUIRED: recorded reference to the human license review for "
        "this source (catalog entries are license-unverified)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually stream the slice and train (default: dry-run plan only)",
    )
    args = parser.parse_args(argv)

    try:
        source = get_source(args.source)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    license_review_ref = str(args.license_review_ref or "").strip()
    if not license_review_ref:
        print(
            "error: --license-review-ref is required: catalog entries are "
            "license-unverified; pass the recorded reference of a human "
            "license review for this source before any run (dry-run included)",
            file=sys.stderr,
        )
        return 2
    if not source.streamable:
        print(
            f"error: source {source.key!r} is not streamable via "
            "load_dataset(streaming=True); refusing to train from it",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(args.max_mb) or args.max_mb <= 0:
        print(f"error: --max-mb must be a positive number, got {args.max_mb!r}", file=sys.stderr)
        return 2
    if args.vocab_size <= 0:
        print(f"error: --vocab-size must be positive, got {args.vocab_size}", file=sys.stderr)
        return 2

    _print_plan(
        source,
        max_mb=args.max_mb,
        vocab_size=args.vocab_size,
        release_root=args.release_root,
        license_review_ref=license_review_ref,
        execute=args.execute,
    )

    if not args.execute:
        print("[dry-run] no records streamed; pass --execute to stream and train")
        return 0

    loader = load_dataset_fn
    if loader is None:
        from datasets import load_dataset as loader  # type: ignore[import-not-found]

    loader_kwargs: dict[str, Any] = {
        "split": source.split,
        "streaming": True,
        "revision": source.revision,
    }
    loader_args: tuple[Any, ...] = (
        (source.hf_dataset_id, source.config)
        if source.config is not None
        else (source.hf_dataset_id,)
    )
    try:
        loaded = loader(*loader_args, **loader_kwargs)
        records = _iter_split_records(loaded, source)
        report = train_tokenizer_from_stream(
            iter_source_texts(source, records),
            vocab_size=args.vocab_size,
            max_mb=args.max_mb,
            release_root=args.release_root,
            release_version=args.release_version,
            source=_source_manifest_record(source),
            license_review_ref=license_review_ref,
        )
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    verification = report["verification"]
    print(
        f"Streamed slice: records_seen={report['records_seen']} "
        f"records_written={report['records_written']} "
        f"records_skipped={report['records_skipped']} "
        f"bytes_written={report['corpus_bytes']} capped={report['capped']}"
    )
    print(f"corpus_sha256: {report['corpus_sha256']}")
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
    print(f"release_version: {report['release_version']}")
    print(f"release_path: {report['release_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
