"""Train the production Soren tokenizer from a streamed corpus slice (WP51).

Consumes records one at a time from an injected iterable of texts and writes
them to a temporary file, so neither the caller nor this module ever builds a
list of the whole corpus. Consumption stops as soon as the written slice
reaches ``max_mb`` (record-granular: a record that would exceed the cap is
not written, and no further records are pulled). The capped temp file is then
handed to the existing WP20/WP41 trainer
(:func:`ml.tokenizer.train_tokenizer.train_tokenizer`) with all ten
``SOREN_SPECIAL_TOKENS``, the result is published as a versioned release via
:func:`ml.tokenizer.artifacts.publish_tokenizer_release`, and the reloaded
release is round-trip verified before a report is returned.

Honesty rule (same as WP41): BPE with ``min_frequency=2`` can only use merges
the slice supports, so the *actual* vocab may be below the requested 32768.
The report and manifest always carry requested vs. actual; nothing pads the
vocabulary. An empty stream, or a slice under 200 chars, is refused (the
too-short check is enforced by ``train_tokenizer`` downstream).

The corpus SHA-256 is computed incrementally over exactly the bytes written
to the temp file -- i.e. the hash of the *sampled slice* actually trained on,
not of the full source dataset.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

from ml.tokenizer.artifacts import (
    SOREN_SPECIAL_TOKENS,
    load_tokenizer_release,
    publish_tokenizer_release,
)
from ml.tokenizer.soren_tokenizer import (
    SOREN_VALIDATION_SAMPLES,
    default_soren_tokenizer_version,
    verify_soren_tokenizer,
)
from ml.tokenizer.train_tokenizer import train_tokenizer

__all__ = [
    "MB",
    "StreamedCorpus",
    "max_bytes_from_mb",
    "stream_records_to_tempfile",
    "train_tokenizer_from_stream",
    "train_soren_tokenizer_from_stream",
]

#: 1 MB in this pipeline means 1024 * 1024 bytes (MiB), matching the rest of
#: the repository's byte accounting.
MB = 1024 * 1024

_SEPARATOR = "\n\n"
_SAMPLE_CHARS = 4096
_NON_WHITESPACE = re.compile(r"\S")


def max_bytes_from_mb(max_mb: float) -> int:
    """Convert a ``--max-mb`` value to a byte cap, validating it first."""
    if isinstance(max_mb, bool) or not isinstance(max_mb, (int, float)):
        raise ValueError(f"max_mb must be a positive number, got {max_mb!r}")
    if not math.isfinite(max_mb) or max_mb <= 0:
        raise ValueError(f"max_mb must be a positive number, got {max_mb!r}")
    cap = int(max_mb * MB)
    if cap < 1:
        raise ValueError(f"max_mb={max_mb!r} is too small to hold a single byte")
    return cap


@dataclass(frozen=True)
class StreamedCorpus:
    """Bookkeeping for one streamed-to-disk corpus slice."""

    path: Path
    records_seen: int
    records_written: int
    records_skipped: int
    bytes_written: int
    chars_written: int
    corpus_sha256: str
    sample_text: str
    capped: bool
    max_bytes: int
    has_non_whitespace: bool


def stream_records_to_tempfile(
    records: Iterable[Any],
    *,
    max_mb: float = 200.0,
    max_records: int | None = None,
) -> StreamedCorpus:
    """Stream text records to a temp file, stopping at the cap.

    Only one record is held in memory at a time. Records are joined with a
    blank line (``"\\n\\n"``), exactly as ``"\\n\\n".join(written_records)``
    would produce, and are counted/hashed as written. Non-string and
    whitespace-only records are skipped and counted. The caller owns
    ``result.path`` and must unlink it.
    """
    cap = max_bytes_from_mb(max_mb)
    if max_records is not None and (
        isinstance(max_records, bool)
        or not isinstance(max_records, int)
        or max_records <= 0
    ):
        raise ValueError(f"max_records must be a positive int or None, got {max_records!r}")

    separator_bytes = _SEPARATOR.encode("utf-8")
    digest = hashlib.sha256()
    records_seen = 0
    records_written = 0
    records_skipped = 0
    bytes_written = 0
    chars_written = 0
    has_non_whitespace = False
    capped = False
    sample_parts: list[str] = []
    sample_chars = 0

    with tempfile.NamedTemporaryFile(
        mode="wb", suffix=".txt", prefix="soren-streamed-corpus-", delete=False
    ) as handle:
        path = Path(handle.name)
        for record in records:
            records_seen += 1
            if not isinstance(record, str) or _NON_WHITESPACE.search(record) is None:
                records_skipped += 1
                continue
            encoded = record.encode("utf-8")
            separator_len = len(separator_bytes) if records_written else 0
            if bytes_written + separator_len + len(encoded) > cap:
                capped = True
                break
            if separator_len:
                handle.write(separator_bytes)
                digest.update(separator_bytes)
                bytes_written += separator_len
                chars_written += len(_SEPARATOR)
            handle.write(encoded)
            digest.update(encoded)
            bytes_written += len(encoded)
            chars_written += len(record)
            records_written += 1
            has_non_whitespace = True
            if sample_chars < _SAMPLE_CHARS:
                piece = (_SEPARATOR if len(sample_parts) else "") + record
                take = piece[: _SAMPLE_CHARS - sample_chars]
                sample_parts.append(take)
                sample_chars += len(take)
            if max_records is not None and records_written >= max_records:
                capped = True
                break

    return StreamedCorpus(
        path=path,
        records_seen=records_seen,
        records_written=records_written,
        records_skipped=records_skipped,
        bytes_written=bytes_written,
        chars_written=chars_written,
        corpus_sha256=digest.hexdigest(),
        sample_text="".join(sample_parts),
        capped=capped,
        max_bytes=cap,
        has_non_whitespace=has_non_whitespace,
    )


def train_tokenizer_from_stream(
    records: Iterable[Any],
    *,
    vocab_size: int = 32768,
    max_mb: float = 200.0,
    max_records: int | None = None,
    release_root: Path,
    release_version: str | None = None,
    source: dict[str, Any] | None = None,
    license_review_ref: str = "",
) -> dict[str, Any]:
    """Train and publish a Soren tokenizer from a streamed slice of texts.

    ``records`` is any iterable of texts (str); it is consumed lazily and
    never materialized as a whole. Only the first ``max_mb`` MiB of written
    records (plus one pulled-but-rejected record at the boundary) is
    consumed. Returns a report with requested vs. actual vocab sizes, the
    streamed slice's SHA-256, records/bytes seen and written, the
    round-trip verification of the reloaded release, and special-token IDs.
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError(f"vocab_size must be a positive int, got {vocab_size!r}")

    streamed = stream_records_to_tempfile(records, max_mb=max_mb, max_records=max_records)
    try:
        if streamed.records_written == 0 or not streamed.has_non_whitespace:
            raise ValueError(
                "streamed corpus is empty: no text records received; "
                "refusing to train a tokenizer"
            )
        # train_tokenizer enforces the >= 200 char minimum downstream.
        tokenizer = train_tokenizer(
            streamed.path,
            vocab_size,
            special_tokens=SOREN_SPECIAL_TOKENS,
        )
    finally:
        streamed.path.unlink(missing_ok=True)

    actual_vocab_size = tokenizer.get_vocab_size()
    verification = verify_soren_tokenizer(tokenizer)
    if not verification["passed"]:
        reasons = sorted({item["reason"] for item in verification["failures"]})
        raise ValueError(f"Soren tokenizer verification failed: {', '.join(reasons)}")

    warning = None
    if actual_vocab_size < vocab_size:
        warning = (
            f"requested vocab size {vocab_size} is not achievable on this "
            f"streamed slice; actual vocab size is {actual_vocab_size} "
            "(corpus slice too small for the requested vocabulary)"
        )

    version = release_version or default_soren_tokenizer_version(
        actual_vocab_size, streamed.corpus_sha256
    )
    training_config: dict[str, Any] = {
        "pipeline": "soren-production-tokenizer-wp51",
        "production_tokenizer": True,
        "corpus_sha256": streamed.corpus_sha256,
        # Alias: the hash above is over the sampled slice actually written.
        "corpus_sample_sha256": streamed.corpus_sha256,
        "corpus_chars": streamed.chars_written,
        "corpus_bytes": streamed.bytes_written,
        "records_seen": streamed.records_seen,
        "records_written": streamed.records_written,
        "records_skipped": streamed.records_skipped,
        "max_mb": float(max_mb),
        "max_bytes": streamed.max_bytes,
        "max_records": max_records,
        "capped": streamed.capped,
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": actual_vocab_size,
        "vocab_size": actual_vocab_size,
        "vocab_size_warning": warning,
        "minimum_frequency": 2,
        "initial_alphabet": "sorted ByteLevel alphabet",
        "special_tokens": list(SOREN_SPECIAL_TOKENS),
        "license_review_ref": str(license_review_ref or ""),
    }
    if source is not None:
        training_config["source"] = dict(source)

    release = publish_tokenizer_release(
        tokenizer,
        Path(release_root),
        version,
        training_config=training_config,
        validation_samples=(*SOREN_VALIDATION_SAMPLES, streamed.sample_text),
    )

    loaded, manifest = load_tokenizer_release(release)
    reloaded_verification = verify_soren_tokenizer(loaded)
    if not reloaded_verification["passed"]:
        raise RuntimeError("reloaded streamed Soren tokenizer failed verification")

    return {
        "release_path": release,
        "tokenizer_path": release / "tokenizer.json",
        "release_version": version,
        "manifest": manifest,
        "tokenizer_sha256": manifest["sha256"],
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": actual_vocab_size,
        "vocab_size_warning": warning,
        "corpus_sha256": streamed.corpus_sha256,
        "corpus_sha256_sampled": streamed.corpus_sha256,
        "source": dict(source) if source is not None else None,
        "license_review_ref": str(license_review_ref or ""),
        "corpus_chars": streamed.chars_written,
        "corpus_bytes": streamed.bytes_written,
        "records_seen": streamed.records_seen,
        "records_written": streamed.records_written,
        "records_skipped": streamed.records_skipped,
        "max_mb": float(max_mb),
        "max_bytes": streamed.max_bytes,
        "capped": streamed.capped,
        "verification": reloaded_verification,
        "special_token_ids": reloaded_verification["special_token_ids"],
    }


#: Alias matching the WP41 naming (``train_and_publish_soren_tokenizer``).
train_soren_tokenizer_from_stream = train_tokenizer_from_stream
