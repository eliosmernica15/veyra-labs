#!/usr/bin/env python3
"""Free remote Soren training on HF Jobs cpu-basic (2 vCPU / 16 GB, FREE flavor).

Trains the real Soren-125M architecture (124,278,528 params) on licensed text:
this repository's own README/docs/code comments (repo-owner authored) plus the
repo's existing processed datasets. A fresh BPE tokenizer is trained on that
corpus and bound to the checkpoint. The model is initialised from scratch.

Honest scope: repo text is ~0.84 MB, so this is a small-data training run. It
produces a real, reloadable checkpoint that can be served, but the model will
be weak (it cannot be smart from <1 MB of text). Real capability needs a large
licensed corpus and GPU pretraining, which remain budget-gated.

Production streaming mode (WP50): with ``--stream-corpus --corpus-source KEY``
records are streamed from the pinned HF dataset revision (never downloaded
wholesale), filtered, tokenized with a *pinned* tokenizer release loaded from
``--tokenizer-path`` (never retrained per run), and packed into windows. A
record cursor (``corpus_cursor_records``) is persisted in the checkpoint
metadata / ``training_history.json`` so the next run resumes by skipping that
many stream records. Without ``--stream-corpus`` the repo-corpus behaviour
below is unchanged.

Run remotely with:
    hf jobs uv run --flavor cpu-basic --timeout 2h \
        --with torch --with tokenizers --with safetensors --with huggingface-hub \
        --with psutil --with numpy --with pyyaml --with datasets \
        scripts/free_remote_train.py [--steps N] [--seq-len 256] [--batch-size 1]

Env:
    HF_TOKEN   required only for checkpoint upload (passed as job secret)
    SOREN_UPLOAD_REPO  destination model repo (default eliosmernica15/soren-models)
    SOREN_LICENSE_REVIEW_REF  operator-recorded license review reference;
        required with --stream-corpus. Not a secret (workflow inputs are
        visible in logs); HF_TOKEN stays a secret.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch",
#     "tokenizers<1.0",
#     "safetensors",
#     "huggingface-hub",
#     "psutil",
#     "numpy",
#     "pyyaml",
#     "datasets",
# ]
# ///
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch
from typing import Any, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def clone_repo(dest: Path, commit: str) -> Path:
    if not (dest / ".git").exists():
        subprocess.run(
            ["git", "clone", "--quiet", "https://github.com/eliosmernica15/veyra-labs.git", str(dest)],
            check=True,
        )
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", commit], check=True)
    return dest


def collect_corpus(repo: Path) -> Path:
    texts: list[str] = []
    for pat in ("README.md", "docs/**/*.md", "ml/**/*.py", "scripts/*.py", "apps/**/*.py"):
        for path in sorted(repo.glob(pat)):
            if path.is_file():
                try:
                    texts.append(path.read_text(encoding="utf-8"))
                except (UnicodeDecodeError, OSError):
                    texts.append(path.read_text(encoding="utf-8", errors="replace"))
    corpus = Path("/tmp/soren_corpus.txt")
    corpus.write_text("\n\n".join(texts), encoding="utf-8")
    return corpus


# ---------------------------------------------------------------------------
# Production streaming corpus path (WP50): pure helpers, no torch / network.
# These are unit-tested with fake records in
# tests/unit/test_soren_production_train.py.
# ---------------------------------------------------------------------------

STREAM_MIN_CHARS = 200  # mirrors scripts/ingest_corpus.py default min_chars
DEFAULT_CORPUS_MAX_MB = 50.0


def _document_hash(text: str) -> str:
    """Whitespace-normalized digest, identical to scripts.ingest_corpus."""
    normalized = " ".join(text.split()).strip()
    return hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()


def _normalized_sha256(text: str) -> str:
    """Digest identical to ml.data.withdrawal.normalized_content_sha256."""
    normalized = " ".join(text.split()).casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _record_text(record: Any, text_fields: Iterable[str]) -> str | None:
    if not isinstance(record, Mapping):
        return None
    for field in text_fields or ("text",):
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _is_withdrawn(text: str, ledger: Any) -> bool:
    """True when ``text`` is on the withdrawal denylist.

    Supports a real ``ml.data.withdrawal.WithdrawalLedger`` (``denylist`` of
    normalized_content_sha256 digests; it has no ``is_withdrawn`` method) and
    duck-typed fakes exposing ``is_withdrawn(digest)`` (ingest_corpus hash).
    """
    if ledger is None:
        return False
    deny = getattr(ledger, "denylist", None)
    if deny is not None:
        deny_set = set(deny)
        return _document_hash(text) in deny_set or _normalized_sha256(text) in deny_set
    fn = getattr(ledger, "is_withdrawn", None)
    if callable(fn):
        return bool(fn(_document_hash(text))) or bool(fn(_normalized_sha256(text)))
    return False


def validate_stream_corpus_args(
    *,
    stream_corpus: bool = False,
    corpus_source: str = "",
    tokenizer_path: str = "",
    license_review_ref: str = "",
    corpus_max_mb: float = DEFAULT_CORPUS_MAX_MB,
    corpus_offset: int = 0,
) -> None:
    """Refuse incomplete streaming configurations before any clone/download.

    Raises ValueError with an operator-actionable message. ``--corpus-source``
    requires ``--stream-corpus`` (a corpus label on a repo-corpus run would be
    false provenance); streaming requires a pinned tokenizer path and a
    recorded license review reference (env SOREN_LICENSE_REVIEW_REF or flag).
    """
    if corpus_offset is not None and int(corpus_offset) < 0:
        raise ValueError("--corpus-offset must be >= 0 (it is a stream-record cursor)")
    if corpus_source and not stream_corpus:
        raise ValueError(
            "--corpus-source requires --stream-corpus; refusing to train the repo "
            "corpus under an external corpus-source label"
        )
    if stream_corpus:
        if not str(corpus_source or "").strip():
            raise ValueError("--stream-corpus requires --corpus-source KEY (a ml.data.corpus_sources catalog key)")
        if not str(tokenizer_path or "").strip():
            raise ValueError(
                "--stream-corpus requires --tokenizer-path <pinned tokenizer release>: "
                "load tokenizer.json from that release instead of retraining per run"
            )
        if not str(license_review_ref or "").strip():
            raise ValueError(
                "--stream-corpus requires a recorded license review ref: set env "
                "SOREN_LICENSE_REVIEW_REF (not a secret; workflow inputs are visible "
                "in logs) or pass --license-review-ref, after a human license review"
            )
        try:
            max_mb = float(corpus_max_mb)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"--corpus-max-mb must be a number, got {corpus_max_mb!r}") from exc
        if max_mb <= 0:
            raise ValueError("--corpus-max-mb must be > 0 when --stream-corpus is set (cap on bytes kept this run)")


def resolve_corpus_source(key: str):
    """Catalog lookup refusing unknown keys and non-streamable sources."""
    from ml.data.corpus_sources import get_source

    try:
        source = get_source(key)
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    if not getattr(source, "streamable", False):
        raise ValueError(
            f"corpus source {source.key!r} is not streamable via load_dataset(streaming=True); refusing"
        )
    return source


def _rss_mb() -> float | None:
    """Process RSS in MiB when psutil is available (stage diagnostics)."""
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001 - diagnostics must never break training
        return None


def consume_streamed_records(
    source: Any,
    records: Iterable[Any],
    *,
    offset: int = 0,
    max_bytes: int = 50_000_000,
    min_chars: int = STREAM_MIN_CHARS,
    ledger: Any = None,
    progress_every: int = 2000,
    stall_timeout_s: float = 180.0,
) -> tuple[list[str], dict[str, int]]:
    """Filter a stream starting at record ``offset``; return kept texts + stats.

    Cursor semantics (the chaining contract):
    * the first ``offset`` records are skipped unread-for-training;
    * ``cursor_records == offset + seen_this_run`` where seen_this_run counts
      every post-offset record that received a keep/drop decision (kept,
      short, duplicate or withdrawn);
    * a record that would push kept bytes over ``max_bytes`` stops the run
      *without* being counted in the cursor, so the next run (starting at
      the persisted cursor) re-reads and keeps it. No record is lost at a
      cap boundary.
    Dedup is within this run only (seen-set is not persisted).
    """
    if int(offset) < 0:
        raise ValueError("--corpus-offset must be >= 0")
    if int(max_bytes) <= 0:
        raise ValueError("max_bytes must be > 0")
    text_fields = getattr(source, "text_fields", ("text",)) or ("text",)
    iterator: Any = records
    skipped = 0
    # Prefer dataset-level skip(): datasets can skip whole shards without
    # materialising every skipped record in Python (a manual per-record
    # skip of a large cursor was killed with exit 137 on a free runner).
    # Falls back to manual iteration for plain iterables / test fakes.
    skip_fn = getattr(records, "skip", None)
    if int(offset) > 0 and callable(skip_fn):
        try:
            iterator = skip_fn(int(offset))
            skipped = int(offset)
            print(f"stream: dataset-level skip({int(offset)}) applied rss_mb={_rss_mb()}", flush=True)
        except Exception as exc:  # noqa: BLE001 - fall back to manual skip below
            print(f"stream: dataset-level skip failed ({exc}); falling back to manual skip", flush=True)
            iterator = records
            skipped = 0
    if skipped < int(offset):
        iterator = iter(iterator)
        for _ in range(int(offset) - skipped):
            try:
                next(iterator)
            except StopIteration:
                break
            skipped += 1
            if progress_every and skipped % int(progress_every) == 0:
                print(f"stream: skipping {skipped}/{int(offset)} records rss_mb={_rss_mb()}", flush=True)
    else:
        iterator = iter(iterator)

    texts: list[str] = []
    seen_hashes: set[str] = set()
    seen_this_run = kept = short = duplicate = withdrawn = 0
    bytes_kept = 0
    record_spans: list[tuple[int, int]] = []
    record_bytes: list[int] = []  # UTF-8 bytes per kept doc, parallel to record_spans

    # Per-record stall timeout (WP74): a stalled HF streaming next() hung
    # run 53225969615 silently for ~79 min with no traceback (found live:
    # output stopped mid-consume, job then failed). SIGALRM interrupts the
    # blocking read on Linux runners; platforms without it (Windows,
    # non-main thread) degrade to no timeout.
    _sigalrm = getattr(signal, "SIGALRM", None)
    _old_handler = None
    _timer_ok = False
    if stall_timeout_s and stall_timeout_s > 0 and _sigalrm is not None and hasattr(signal, "setitimer"):
        def _on_stall(_signum, _frame):
            raise TimeoutError(
                f"corpus stream stalled >{stall_timeout_s}s waiting for a record "
                f"(seen_this_run={seen_this_run} kept={kept} bytes_kept={bytes_kept})"
            )

        try:
            _old_handler = signal.signal(_sigalrm, _on_stall)
            _timer_ok = True
        except (ValueError, OSError):
            _timer_ok = False

    def _arm_stall_timer() -> None:
        if _timer_ok:
            signal.setitimer(signal.ITIMER_REAL, float(stall_timeout_s))

    try:
        while True:
            _arm_stall_timer()
            try:
                record = next(iterator)
            except StopIteration:
                break
            text = _record_text(record, text_fields)
            if text is None or len(text) < min_chars:
                seen_this_run += 1
                short += 1
                if progress_every and seen_this_run % int(progress_every) == 0:
                    print(
                        f"stream: kept={kept} seen_this_run={seen_this_run} short={short} rss_mb={_rss_mb()}",
                        flush=True,
                    )
                continue
            digest = _document_hash(text)
            if digest in seen_hashes:
                seen_this_run += 1
                duplicate += 1
                continue
            if _is_withdrawn(text, ledger):
                seen_this_run += 1
                withdrawn += 1
                continue
            encoded = len(text.encode("utf-8", errors="replace"))
            if bytes_kept + encoded > max_bytes:
                break  # terminating record: not consumed, not in cursor (see docstring)
            seen_hashes.add(digest)
            texts.append(text)
            record_spans.append((int(offset) + seen_this_run, int(offset) + seen_this_run + 1))
            record_bytes.append(int(encoded))
            seen_this_run += 1
            kept += 1
            bytes_kept += encoded
            if progress_every and seen_this_run % int(progress_every) == 0:
                print(
                    f"stream: kept={kept} seen_this_run={seen_this_run} bytes_kept={bytes_kept} rss_mb={_rss_mb()}",
                    flush=True,
                )
    finally:
        if _timer_ok:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(_sigalrm, _old_handler)
    stats = {
        "seen": seen_this_run,
        "seen_this_run": seen_this_run,
        "kept": kept,
        "short": short,
        "duplicate": duplicate,
        "withdrawn": withdrawn,
        "bytes": bytes_kept,
        "bytes_kept": bytes_kept,
        "bytes_kept_this_run": bytes_kept,
        "offset": int(offset),
        "records_skipped": skipped,
        "cursor_records": int(offset) + seen_this_run,
    }
    if record_spans:
        stats["record_cursors"] = record_spans
        stats["record_bytes"] = record_bytes
    return texts, stats


# Alias: the streaming consumer under its other natural name.
consume_corpus_stream = consume_streamed_records


def token_spans_for_texts(
    texts: list[str], tokenizer: Any, eos_token_id: int | None
) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize kept texts and return ``(ids, per-text [start, end) spans)``.

    Each kept document contributes its tokens plus one EOS token. The spans
    let training advance the record cursor only over documents whose tokens
    were actually consumed, instead of jumping past a whole loaded slice
    after a short run.
    """
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    for text in texts:
        start = len(ids)
        ids.extend(tokenizer.encode(text).ids)
        if eos_token_id is not None:
            ids.append(int(eos_token_id))
        spans.append((start, len(ids)))
    return ids, spans


def cursor_after_consumed_tokens(
    *,
    offset: int,
    record_spans: list[tuple[int, int]] | None,
    document_spans: list[tuple[int, int]],
    consumed_end: int,
) -> int:
    """Record cursor after consuming token prefix ``[0, consumed_end)`` (legacy).

    A record is fully consumed only when every one of its tokens lies before
    the consumed end. If consumption stops mid-document, the cursor stays at
    that document's stream index so the next run re-reads it whole (some
    repeated tokens are preferable to silently skipping half a document).
    Without span metadata, fall back to the pre-loaded slice end (offset +
    kept records) for backward compatibility with old checkpoints.

    NOTE: prefix semantics are only valid for sequential consumption. The
    training loop consumes *shuffled* windows, so production cursor
    accounting uses :func:`cursor_after_touched_windows` instead.
    """
    if not record_spans:
        return int(offset) + len(document_spans)
    cursor = int(offset)
    for doc_index, (_start, end) in enumerate(document_spans):
        if end > consumed_end:
            break
        cursor = int(record_spans[doc_index][1])
    return cursor


def cursor_after_touched_windows(
    *,
    offset: int,
    record_spans: list[tuple[int, int]] | None,
    document_spans: list[tuple[int, int]],
    touched_windows: Iterable[int],
    seq_len: int,
) -> int:
    """Record cursor after training on a *set* of windows (shuffled epochs).

    Windows are the non-overlapping chunks ``ids[j*seq:(j+1)*seq]``. A
    document is fully consumed only when every window overlapping its token
    span was touched at least once. The cursor advances over the longest
    fully-consumed document prefix only: the first not-fully-consumed
    document stops the cursor, so no untrained document is ever skipped,
    however scattered the touched windows are. Without span metadata, fall
    back to the pre-loaded slice end (offset + kept records).
    """
    if not record_spans:
        return int(offset) + len(document_spans)
    if int(seq_len) <= 0:
        raise ValueError("seq_len must be > 0")
    touched = {int(w) for w in touched_windows}
    cursor = int(offset)
    for doc_index, (start, end) in enumerate(document_spans):
        if end <= start:
            cursor = int(record_spans[doc_index][1])
            continue
        first_window = int(start) // int(seq_len)
        last_window = (int(end) - 1) // int(seq_len)
        if any(w not in touched for w in range(first_window, last_window + 1)):
            break
        cursor = int(record_spans[doc_index][1])
    return cursor


def remaining_window_order(num_windows: int, touched: Iterable[int], seed: int) -> list[int]:
    """Shuffled order over windows not yet touched (cumulative epoch resume)."""
    touched_set = {int(w) for w in touched}
    remaining = [i for i in range(int(num_windows)) if i not in touched_set]
    random.Random(int(seed)).shuffle(remaining)
    return remaining


def prefix_bytes_at_cursor(
    record_spans: list[tuple[int, int]] | None,
    record_bytes: Iterable[int] | None,
    cursor: int,
) -> int:
    """Kept bytes of documents whose record span ends at or before ``cursor``."""
    if not record_spans or not record_bytes:
        return 0
    return sum(int(b) for (_s, e), b in zip(record_spans, record_bytes) if int(e) <= int(cursor))


def cumulative_touched_windows(
    resume_training: Mapping[str, Any] | None,
    *,
    offset: int,
    loaded_cursor: int,
    tokens_loaded: int,
    num_windows: int,
) -> set[int]:
    """Prior cumulative touched-window set, only for the *identical* slice.

    Window indices are only meaningful for the exact loaded slice, so the
    set is reused only when the resume checkpoint recorded the same stream
    offset, loaded-slice cursor, and token count; otherwise epoch state
    resets (a new slice starts a new epoch).
    """
    if not resume_training:
        return set()
    if int(resume_training.get("corpus_offset") or 0) != int(offset):
        return set()
    if int(resume_training.get("corpus_loaded_cursor_records") or 0) != int(loaded_cursor):
        return set()
    if int(resume_training.get("tokens_loaded") or 0) != int(tokens_loaded):
        return set()
    prior = resume_training.get("windows_touched_cumulative") or []
    return {int(w) for w in prior if 0 <= int(w) < int(num_windows)}


def shuffled_window_order(num_windows: int, seed: int) -> list[int]:
    """Deterministic shuffled epoch order over window indices (no replacement)."""
    order = list(range(int(num_windows)))
    random.Random(int(seed)).shuffle(order)
    return order


def warmup_cosine_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup then cosine decay (mirrors the existing LambdaLR shape)."""
    if total_steps <= 0:
        return float(peak_lr)
    warmup = max(0, min(int(warmup_steps), int(total_steps)))
    if warmup and step < warmup:
        return float(peak_lr) * float(step + 1) / float(warmup)
    if step >= total_steps:
        return float(peak_lr) * float(min_lr_ratio)
    decay_span = max(1, int(total_steps) - warmup)
    progress = float(step - warmup) / float(decay_span)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    floor = float(peak_lr) * float(min_lr_ratio)
    return floor + (float(peak_lr) - floor) * cosine


ARCH_CHOICES = ("soren125m", "moe350m")


def build_training_config(arch: str, *, vocab_size: int, seq_len: int):
    """Trainer config for ``arch`` at this run's vocab/context (WP64).

    ``soren125m`` is the historical dense config (byte-identical fields);
    ``moe350m`` is the shared+routed MoE config (349,075,200 total /
    144,994,560 active at vocab 32,768). Only vocab/context are overridden;
    architecture_version and every other field come from ``ml.models.soren``.
    """
    from dataclasses import replace

    from ml.models.soren import soren_125m_config, soren_moe_350m_config

    builders = {"soren125m": soren_125m_config, "moe350m": soren_moe_350m_config}
    builder = builders.get(str(arch or "").strip().lower())
    if builder is None:
        raise ValueError(f"unknown --arch {arch!r}; expected one of {ARCH_CHOICES}")
    if int(vocab_size) < 1 or int(seq_len) < 1:
        raise ValueError("vocab_size and seq_len must be >= 1")
    return replace(builder(), vocab_size=int(vocab_size), context_length=int(seq_len))


def prior_cursor_fields(resume_meta: Mapping[str, Any] | None) -> tuple[int, int, str]:
    """(cursor_records, cumulative_bytes_kept, corpus_source) from checkpoint metadata."""
    if not resume_meta:
        return 0, 0, ""
    training = resume_meta.get("training") or {}
    if not isinstance(training, Mapping):
        return 0, 0, ""
    return (
        int(training.get("corpus_cursor_records") or 0),
        int(training.get("corpus_bytes_kept") or 0),
        str(training.get("corpus_source") or ""),
    )


def effective_corpus_offset(
    *,
    requested_offset: int = 0,
    resume_meta: Mapping[str, Any] | None = None,
    corpus_source: str = "",
) -> int:
    """Start cursor: explicit --corpus-offset (>0) wins, else resume cursor.

    Resuming a streaming run from a checkpoint of a *different* (or no)
    corpus refuses: a record cursor is only meaningful within one pinned
    stream revision.
    """
    prior_records, _prior_bytes, prior_source = prior_cursor_fields(resume_meta)
    if resume_meta and corpus_source and prior_source != corpus_source:
        raise ValueError(
            f"resume checkpoint corpus_source={prior_source or None!r} != requested "
            f"{corpus_source!r}; refusing to mix corpora/cursors across sources"
        )
    if requested_offset and int(requested_offset) > 0:
        return int(requested_offset)
    return prior_records


def select_tokenizer_mode(*, stream_corpus: bool = False, has_resume_tokenizer: bool = False) -> str:
    """Tokenizer path selection: resumed checkpoint > pinned release > train.

    A resumed run must reuse the checkpoint tokenizer (weights are bound to
    its vocab); a fresh streaming run must load the pinned release; only the
    repo-corpus fresh run trains a tokenizer.
    """
    if has_resume_tokenizer:
        return "resume"
    if stream_corpus:
        return "pinned"
    return "train"


def resolve_pinned_tokenizer_path(
    tokenizer_path: str,
    *,
    upload_repo: str = "eliosmernica15/soren-models",
    dataset_repo: str = "eliosmernica15/soren-datasets",
    downloader: Any = None,
) -> Path:
    """Resolve ``--tokenizer-path`` to a local tokenizer.json (no retraining).

    Accepts a local tokenizer.json file, a local release directory containing
    tokenizer.json, an ``hf://datasets/<repo>/<subpath>`` URI, or an HF repo
    subpath / release dir name. Resolution tries the model repo first, then
    the dataset repo (where production tokenizer releases are published,
    e.g. ``tokenizers/<release>/tokenizer.json``). ``downloader(repo, fname,
    repo_type)`` is injectable for tests (no network).
    """
    raw = str(tokenizer_path or "").strip()
    if not raw:
        raise ValueError("--tokenizer-path is required for --stream-corpus (pinned tokenizer release)")
    local = Path(raw)
    if local.is_file():
        return local
    if local.is_dir():
        candidate = local / "tokenizer.json"
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"pinned tokenizer release dir {local} has no tokenizer.json")
    filename = raw if raw.endswith("tokenizer.json") else f"{raw.rstrip('/')}/tokenizer.json"
    if downloader is None:
        def _default_downloader(repo: str, fname: str, repo_type: str = "model") -> str:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(repo, fname, repo_type=repo_type)

        downloader = _default_downloader
    attempts = [(upload_repo, filename, "model"), (dataset_repo, filename, "dataset")]
    # Explicit hf://datasets/<repo>/<subpath> URI selects the dataset repo only.
    if raw.startswith("hf://datasets/"):
        rest = raw[len("hf://datasets/"):]
        parts = rest.split("/", 1)
        if len(parts) == 2:
            attempts = [(parts[0], parts[1] if parts[1].endswith("tokenizer.json") else f"{parts[1].rstrip('/')}/tokenizer.json", "dataset")]
        filename = attempts[0][1]
    errors: list[str] = []
    for repo, fname, repo_type in attempts:
        try:
            downloaded = downloader(repo, fname, repo_type)
        except TypeError:
            downloaded = downloader(repo, fname)  # legacy test doubles
        except Exception as exc:  # noqa: BLE001 - collect and try next repo
            errors.append(f"{repo}:{fname} ({repo_type}): {exc}")
            continue
        path = Path(str(downloaded))
        if path.is_file():
            return path
        errors.append(f"{repo}:{fname} did not produce a file")
    raise ValueError(
        f"cannot resolve pinned tokenizer {raw!r} locally or via HF ({'; '.join(errors)})"
    )


def source_attribution(source: Any = None, license_review_ref: str = "") -> str:
    """One-line ODC-By / license attribution recorded in checkpoint metadata."""
    if source is None:
        return (
            "Repository-owned text (README/docs/code in eliosmernica15/veyra-labs); "
            "no external dataset. Corpus-source attribution fields are null for this run."
        )
    license_name = str(getattr(source, "license", "") or "")
    text = (
        f"Data attribution: {source.hf_dataset_id}@{source.revision} "
        f"(corpus_source={source.key}), license {license_name}. "
        f"Source: https://huggingface.co/datasets/{source.hf_dataset_id} "
    )
    if "odc" in license_name.lower():
        text += (
            "ODC-By 1.0 attribution required on redistribution: credit "
            f"{source.hf_dataset_id} as the source of this data. "
        )
    if license_review_ref:
        text += f"License review ref (operator-recorded, not a secret): {license_review_ref}. "
    text += (
        "Catalog license_verified=False; the Hub license tag is the publisher's "
        "claim, not Soren legal sign-off."
    )
    return text.strip()


def build_notice(
    source: Any = None,
    *,
    license_review_ref: str = "",
    cursor_records: int = 0,
    bytes_kept: int = 0,
) -> str:
    """NOTICE / data-attribution file content uploaded inside the checkpoint."""
    lines = [
        "NOTICE - Soren training data attribution",
        "========================================",
        "",
        source_attribution(source, license_review_ref),
        "",
    ]
    if source is None:
        lines += [
            "Corpus source: repository-owned text only (no external dataset streamed).",
            "Licenses for external data: none applicable to this run.",
        ]
    else:
        lines += [
            f"corpus_source: {source.key}",
            f"hf_dataset_id: {source.hf_dataset_id}",
            f"revision: {source.revision}",
            f"config: {getattr(source, 'config', None)}",
            f"split: {getattr(source, 'split', 'train')}",
            f"license: {source.license}",
            f"hf_license_tags: {', '.join(getattr(source, 'hf_license_tags', ()) or ())}",
            f"license_verified (catalog): {getattr(source, 'license_verified', False)}",
            f"license_review_ref: {license_review_ref or '(none recorded)'}",
            f"hub_url: https://huggingface.co/datasets/{source.hf_dataset_id}",
            f"corpus_cursor_records (next run --corpus-offset): {int(cursor_records or 0)}",
            f"corpus_bytes_kept (cumulative): {int(bytes_kept or 0)}",
            "",
            "License / redistribution notes from the corpus catalog:",
            str(getattr(source, "redistribution_notes", "") or "(none recorded)"),
        ]
        risk_flags = getattr(source, "risk_flags", ()) or ()
        if risk_flags:
            lines += ["", f"risk_flags: {', '.join(risk_flags)}"]
    lines += [
        "",
        "Provided for ODC-By / license attribution compliance. This NOTICE is not",
        "legal advice and does not itself grant rights in underlying third-party",
        "content beyond the cited dataset license.",
        "",
    ]
    return "\n".join(lines)


def write_notice_files(out_dir: Path, notice_text: str) -> list[Path]:
    """Write NOTICE + data-attribution.txt (identical) into the checkpoint dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name in ("NOTICE", "data-attribution.txt"):
        path = out_dir / name
        path.write_text(notice_text, encoding="utf-8")
        written.append(path)
    return written


def corpus_metadata_fields(
    source: Any = None,
    *,
    license_review_ref: str = "",
    cursor_records: int = 0,
    bytes_kept_this_run: int = 0,
    prior_bytes_kept: int = 0,
    actual_vocab: int = 0,
    tokenizer_sha256: str = "",
) -> dict[str, Any]:
    """Checkpoint-metadata corpus fields (mirrored top-level and under training)."""
    attribution = source_attribution(source, license_review_ref if source is not None else "")
    return {
        "corpus_source": getattr(source, "key", None) if source is not None else None,
        "hf_dataset_id": getattr(source, "hf_dataset_id", None) if source is not None else None,
        "revision": getattr(source, "revision", None) if source is not None else None,
        "license": getattr(source, "license", None) if source is not None else None,
        "license_review_ref": (license_review_ref or "") if source is not None else "",
        "corpus_cursor_records": int(cursor_records or 0),
        "corpus_bytes_kept": int(prior_bytes_kept or 0) + int(bytes_kept_this_run or 0),
        "corpus_bytes_kept_this_run": int(bytes_kept_this_run or 0),
        "actual_vocab": int(actual_vocab or 0),
        "tokenizer_sha256": tokenizer_sha256 or "",
        "attribution": attribution,
        "data_attribution": attribution,
    }


def _validate_out_subdir(value: str) -> str:
    subdir = str(value or "").strip().strip("/")
    if not subdir or subdir in {".", ".."} or ".." in Path(subdir).parts or "\\" in subdir:
        raise ValueError("--out-subdir must be a safe relative HF subdir name")
    return subdir


def run_upload_with_retries(
    cmd: list[str],
    *,
    env: dict | None = None,
    attempts: int = 4,
    base_delay_s: float = 30.0,
    _run=subprocess.run,
    _sleep=time.sleep,
) -> int:
    """Run an ``hf upload`` subprocess with backoff retries (WP70).

    HF intermittently returns 403 on the LFS batch endpoint for large
    checkpoint uploads from CI runners; a single transient failure used to
    kill a multi-hour training run at its first checkpoint save. Retries
    with exponential backoff (30s, 60s, 120s...) absorb those. Returns the
    number of attempts used; raises CalledProcessError after exhaustion.
    """
    last_exc: Exception | None = None
    for attempt in range(1, int(attempts) + 1):
        try:
            _run(cmd, check=True, env=env)
            return attempt
        except subprocess.CalledProcessError as exc:
            last_exc = exc
            if attempt >= int(attempts):
                raise
            delay = float(base_delay_s) * (2 ** (attempt - 1))
            print(f"upload attempt {attempt} failed (exit {exc.returncode}); retrying in {delay:.0f}s", flush=True)
            _sleep(delay)
    assert last_exc is not None  # unreachable
    raise last_exc


def upload_env(base_env: dict | None = None) -> dict:
    """Env for hf upload subprocesses: SOREN_UPLOAD_TOKEN wins when set (WP72).

    Lets one run read bases/datasets with the account-1 token (HF_TOKEN)
    while writing new checkpoints to a second account's repo.
    """
    env = dict(os.environ if base_env is None else base_env)
    upload_token = os.environ.get("SOREN_UPLOAD_TOKEN", "").strip()
    if upload_token:
        env["HF_TOKEN"] = upload_token
    return env


def _upload_order(directory: Path) -> list[Path]:
    """Checkpoint upload order: manifest.json LAST (WP70).

    Uploading the manifest first poisoned soren-moe350-v0.3: an interrupted
    final upload left a new manifest describing weights that never arrived,
    so every later resume/SFT sha-verification correctly refused it.
    With the manifest last it acts as the atomic commit marker: a manifest
    whose hashes verify implies every file it lists was already uploaded.
    """
    files = [p for p in directory.rglob("*") if p.is_file()]
    return sorted(files, key=lambda p: (p.name == "manifest.json", p.as_posix()))


class PeriodicCheckpointer:
    """Write + upload complete resumable checkpoints during training.

    ``--save-interval`` previously saved only ``optimizer.pt`` locally, so a
    lost GitHub runner discarded all progress since the last completed job.
    This helper writes the same manifest-verified artifact set as the final
    save (weights, tokenizer, optimizer, history, NOTICE where applicable)
    and uploads it when enabled. A later resume therefore continues from the
    newest periodic checkpoint instead of the last completed long run.
    """

    def __init__(
        self,
        workdir: Path,
        *,
        upload_repo: str,
        upload_enabled: bool,
        out_subdir: str = "soren-125m-v0.1",
    ) -> None:
        self.out_subdir = _validate_out_subdir(out_subdir)
        self.out_dir = workdir / self.out_subdir
        self.upload_repo = upload_repo
        self.upload_enabled = bool(upload_enabled)
        self.uploaded_steps: set[int] = set()

    def build_metadata(
        self,
        model_config: Any,
        *,
        actual_vocab: int,
        tokenizer_sha256: str,
        corpus_fields: dict[str, Any],
        training: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "architecture_version": str(getattr(model_config, "architecture_version", "veyra-007")),
            "model_id": self.out_subdir,
            "config": model_config.to_dict(),
            "vocab_size": actual_vocab,
            "actual_vocab": actual_vocab,
            "tokenizer_sha256": tokenizer_sha256,
            **corpus_fields,
            "training": training,
        }

    def save_and_upload(
        self,
        model: Any,
        optimizer: Any,
        metadata: dict[str, Any],
        tok_path: Path,
        tokenizer_config_text: str,
        *,
        notice_text: str | None,
        history: dict[str, Any],
    ) -> None:
        from ml.models.loader import save_safetensors_checkpoint

        self.out_dir.mkdir(parents=True, exist_ok=True)
        save_safetensors_checkpoint(
            self.out_dir,
            model,
            metadata,
            overwrite=True,
        )
        shutil.copy2(tok_path, self.out_dir / "tokenizer.json")
        torch.save(optimizer.state_dict(), self.out_dir / "optimizer.pt")
        (self.out_dir / "tokenizer_config.json").write_text(
            tokenizer_config_text, encoding="utf-8"
        )
        (self.out_dir / "training_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        if notice_text is not None:
            write_notice_files(self.out_dir, notice_text)
        manifest = {
            p.relative_to(self.out_dir).as_posix(): {
                "sha256": _sha256(p),
                "bytes": p.stat().st_size,
            }
            for p in sorted(self.out_dir.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        }
        (self.out_dir / "manifest.json").write_text(
            json.dumps({"files": manifest}, indent=2, sort_keys=True), encoding="utf-8"
        )
        step = int((metadata.get("training") or {}).get("steps") or 0)
        if self.upload_enabled:
            if not (os.environ.get("SOREN_UPLOAD_TOKEN") or os.environ.get("HF_TOKEN")):
                raise RuntimeError("HF_TOKEN secret required for periodic checkpoint upload")
            for path in _upload_order(self.out_dir):
                if path.is_file():
                    rel = path.relative_to(self.out_dir).as_posix()
                    run_upload_with_retries(
                        [
                            "hf", "upload", self.upload_repo, str(path),
                            f"{self.out_subdir}/{rel}", "--repo-type", "model",
                            "--commit-message", f"Soren periodic checkpoint step {step} (WP56)",
                        ],
                        env=upload_env(),
                    )
                    print(f"periodic uploaded {self.out_subdir}/{rel}", flush=True)
            self.uploaded_steps.add(step)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--arch", choices=list(ARCH_CHOICES), default="soren125m", help="architecture size: dense 125M or MoE 350M (WP64)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=0, help="linear LR warmup steps before cosine decay (0 = constant LR)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="cosine floor as a fraction of peak LR")
    ap.add_argument("--workdir", default="/tmp/soren-run")
    ap.add_argument("--commit", default=os.environ.get("SOREN_SOURCE_COMMIT", "master"))
    ap.add_argument("--repo-url", default="https://github.com/eliosmernica15/veyra-labs.git")
    ap.add_argument("--upload-repo", default=os.environ.get("SOREN_UPLOAD_REPO", "eliosmernica15/soren-models"))
    ap.add_argument("--resume-repo", default=os.environ.get("SOREN_RESUME_REPO", ""), help="HF model repo to download --resume-from and the pinned tokenizer from (default: --upload-repo); enables cross-repo lineage, e.g. resume from soren-models while uploading to soren-models-v2")
    ap.add_argument("--out-subdir", default="soren-125m-v0.1", help="HF model-repo subdir for this checkpoint (never overwrite a different corpus lineage by accident)")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--resume-from", default="", help="HF repo subdir to resume from, e.g. soren-125m-v0.1 (weights-only if no optimizer.pt)")
    ap.add_argument("--target-steps", type=int, default=0, help="cumulative step target; 0 = run --steps more steps")
    ap.add_argument("--save-interval", type=int, default=0, help="upload a complete resumable checkpoint every N steps (0 = final only)")
    ap.add_argument("--stream-corpus", action="store_true", help="production path: stream a pinned licensed corpus instead of the repo corpus")
    ap.add_argument("--corpus-source", default="", help="corpus catalog key (ml.data.corpus_sources), requires --stream-corpus")
    ap.add_argument("--corpus-max-mb", type=float, default=DEFAULT_CORPUS_MAX_MB, help="cap on corpus bytes KEPT this run, in MiB")
    ap.add_argument("--corpus-offset", type=int, default=0, help="stream records to skip this run (cursor); 0 + --resume-from continues at the checkpoint cursor")
    ap.add_argument("--tokenizer-path", default="", help="pinned tokenizer release: local dir/file or HF repo subpath; required with --stream-corpus")
    ap.add_argument("--license-review-ref", default=None, help="operator-recorded license review ref (default: env SOREN_LICENSE_REVIEW_REF); required with --stream-corpus")
    ap.add_argument("--withdrawal-ledger", default=os.environ.get("SOREN_WITHDRAWAL_LEDGER", ""), help="optional withdrawal ledger JSONL to filter against")
    args = ap.parse_args(argv)  # argv=None -> sys.argv (normal CLI)
    try:
        out_subdir = _validate_out_subdir(args.out_subdir)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    license_review_ref = str(args.license_review_ref or os.environ.get("SOREN_LICENSE_REVIEW_REF", "") or "").strip()
    try:
        validate_stream_corpus_args(
            stream_corpus=args.stream_corpus,
            corpus_source=args.corpus_source,
            tokenizer_path=args.tokenizer_path,
            license_review_ref=license_review_ref,
            corpus_max_mb=args.corpus_max_mb,
            corpus_offset=args.corpus_offset,
        )
        stream_source = resolve_corpus_source(args.corpus_source) if args.stream_corpus else None
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 2

    if args.batch_size < 1:
        print("ERROR: --batch-size must be >= 1", flush=True)
        return 2
    if args.warmup_steps < 0 or not (0.0 <= args.min_lr_ratio <= 1.0):
        print("ERROR: --warmup-steps must be >= 0 and --min-lr-ratio within [0, 1]", flush=True)
        return 2
    started = time.time()
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    repo = workdir / "repo"
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", args.repo_url, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", args.commit], check=True)
    sys.path.insert(0, str(repo))

    import torch
    from tokenizers import Tokenizer

    from ml.models.loader import save_safetensors_checkpoint
    from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
    from ml.tokenizer.train_tokenizer import SPECIAL_TOKENS, train_tokenizer

    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

    # --- optional resume from the previous checkpoint on the Hub ----------
    resume_meta: dict = {}
    resume_opt_path: Path | None = None
    prior_steps = 0
    resume_repo = str(args.resume_repo or args.upload_repo)
    if args.resume_from:
        from huggingface_hub import hf_hub_download

        remote = args.resume_from.rstrip("/")
        print(f"resuming from {resume_repo}:{remote}", flush=True)
        base = hf_hub_download(resume_repo, f"{remote}/manifest.json", repo_type="model")
        expected = json.loads(Path(base).read_text(encoding="utf-8"))["files"]
        resumed_dir = workdir / "resume"
        resumed_dir.mkdir(parents=True, exist_ok=True)
        for rel, info in expected.items():
            if rel == "manifest.json":
                continue  # bootstrap manifest cannot hash itself; other files are verified below
            local = resumed_dir / rel
            local.parent.mkdir(parents=True, exist_ok=True)
            got = Path(hf_hub_download(resume_repo, f"{remote}/{rel}", repo_type="model", local_dir=str(workdir / "resume-dl")))
            src_local = workdir / "resume-dl" / remote / rel
            if src_local.is_file():
                shutil.copy2(src_local, local)
            if _sha256(local) != info["sha256"]:
                print(f"ERROR: sha256 mismatch on resume file {rel}", flush=True)
                return 2
        resume_meta = json.loads((resumed_dir / "metadata.json").read_text(encoding="utf-8"))
        prior_steps = int((resume_meta.get("training") or {}).get("steps", 0) or 0)
        opt_candidate = resumed_dir / "optimizer.pt"
        resume_opt_path = opt_candidate if opt_candidate.is_file() else None
        print(f"resume: prior_steps={prior_steps} optimizer={'yes' if resume_opt_path else 'weights-only'}", flush=True)

    # --- corpus + tokenizer: streaming production path vs repo path --------
    # Streaming (--stream-corpus): SKIP collect_corpus/train_tokenizer; load
    # the pinned tokenizer release, stream the pinned dataset revision, and
    # persist a record cursor. Repo path (default): behaviour unchanged.
    source = stream_source
    corpus_stats: dict[str, Any] | None = None
    corpus_bytes_kept_this_run = 0
    prior_bytes_kept = 0
    corpus_cursor_records = 0
    corpus_loaded_cursor_records = 0
    document_spans: list[tuple[int, int]] = []
    record_spans: list[tuple[int, int]] | None = None
    record_bytes: list[int] = []
    corpus_offset_used = int(args.corpus_offset or 0)
    corpus_size_for_meta = 0
    ids: list[int] = []

    if args.stream_corpus:
        assert source is not None
        _prior_cursor, prior_bytes_kept, _prior_source_key = prior_cursor_fields(resume_meta)
        try:
            corpus_offset_used = effective_corpus_offset(
                requested_offset=args.corpus_offset,
                resume_meta=resume_meta,
                corpus_source=source.key,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", flush=True)
            return 2
        max_bytes = int(args.corpus_max_mb * 1024 * 1024)
        ledger = None
        if args.withdrawal_ledger:
            from ml.data.withdrawal import WithdrawalLedger

            ledger = WithdrawalLedger(args.withdrawal_ledger)
            print(f"withdrawal ledger: {len(ledger.denylist)} active hash(es) from {args.withdrawal_ledger}", flush=True)
        resumed_tok = workdir / "resume" / "tokenizer.json"
        tok_mode = select_tokenizer_mode(
            stream_corpus=True,
            has_resume_tokenizer=bool(resume_meta and resumed_tok.is_file()),
        )
        if tok_mode == "resume":
            # Weights are bound to the checkpoint vocab: pinned path is not
            # re-resolved/downloaded on a resume run.
            tok_path = resumed_tok
            tokenizer = Tokenizer.from_file(str(tok_path))
            print(f"resume: reusing checkpoint tokenizer {tok_path} (pinned path not reloaded)", flush=True)
        else:
            try:
                tok_path = resolve_pinned_tokenizer_path(args.tokenizer_path, upload_repo=resume_repo)
            except (ValueError, FileNotFoundError) as exc:
                print(f"ERROR: {exc}", flush=True)
                return 2
            tokenizer = Tokenizer.from_file(str(tok_path))
            print(f"stream: loading pinned tokenizer {tok_path}", flush=True)
        actual_vocab = tokenizer.get_vocab_size()
        tok_sha = _sha256(tok_path)
        print(f"tokenizer vocab={actual_vocab} sha256={tok_sha}", flush=True)
        eos_token_id = tokenizer.token_to_id("</s>")

        from datasets import load_dataset

        print(
            f"stream: opening {source.hf_dataset_id}@{source.revision} config={source.config!r} "
            f"split={source.split!r} offset={corpus_offset_used} rss_mb={_rss_mb()}",
            flush=True,
        )
        stream = load_dataset(source.hf_dataset_id, source.config, split=source.split, streaming=True, revision=source.revision)
        print(f"stream: dataset opened, consuming rss_mb={_rss_mb()}", flush=True)
        texts, corpus_stats = consume_streamed_records(
            source, stream, offset=corpus_offset_used, max_bytes=max_bytes, ledger=ledger
        )
        corpus_cursor_records = int(corpus_stats["cursor_records"])
        corpus_loaded_cursor_records = corpus_cursor_records
        record_spans = corpus_stats.get("record_cursors")  # type: ignore[assignment]
        record_bytes = list(corpus_stats.get("record_bytes") or [])
        corpus_bytes_kept_this_run = int(corpus_stats["bytes_kept_this_run"])
        corpus_size_for_meta = corpus_bytes_kept_this_run
        print(
            f"stream corpus_source={source.key} hf={source.hf_dataset_id}@{source.revision} "
            f"license={source.license} offset={corpus_offset_used} stats={corpus_stats}",
            flush=True,
        )
        if not texts:
            print("ERROR: streamed corpus yielded no kept records at/after the cursor (check --corpus-offset / --corpus-max-mb)", flush=True)
            return 2
        print(f"stream: tokenizing {len(texts)} kept docs rss_mb={_rss_mb()}", flush=True)
        ids, document_spans = token_spans_for_texts(texts, tokenizer, eos_token_id)
        print(f"stream: tokenized tokens_loaded={len(ids)} rss_mb={_rss_mb()}", flush=True)
        texts = []  # raw strings no longer needed once ids/spans exist
        eos_id = eos_token_id or 0
    else:
        corpus = REPO_ROOT / "corpus.txt"
        if not corpus.exists() or corpus.stat().st_size == 0:
            corpus = collect_corpus(repo)
        corpus_size_for_meta = corpus.stat().st_size
        corpus_bytes_kept_this_run = corpus_size_for_meta
        print(f"corpus bytes={corpus_size_for_meta}", flush=True)

        if resume_meta:
            resumed_tok = workdir / "resume" / "tokenizer.json"
            tokenizer = Tokenizer.from_file(str(resumed_tok))
            tok_path = resumed_tok
            print(f"resume: reusing checkpoint tokenizer {tok_path}", flush=True)
        else:
            tokenizer = train_tokenizer(corpus, vocab_size=args.vocab_size)
            tok_path = workdir / "tokenizer.json"
            tokenizer.save(str(tok_path))
        actual_vocab = tokenizer.get_vocab_size()
        tok_sha = _sha256(tok_path)
        print(f"tokenizer vocab={actual_vocab} sha256={tok_sha}", flush=True)

        specials = {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS}
        eos_id = tokenizer.token_to_id("</s>") or 0

        text = corpus.read_text(encoding="utf-8", errors="replace")
        ids = tokenizer.encode(text).ids
        document_spans = [(0, len(ids))] if ids else []

    seq = args.seq_len
    chunks = [ids[i : i + seq] for i in range(0, max(0, len(ids) - seq), seq)]
    if not chunks:
        print("ERROR: corpus too small for one training window", flush=True)
        return 2
    print(f"tokens={len(ids)} windows={len(chunks)} seq_len={seq} rss_mb={_rss_mb()}", flush=True)

    config = build_training_config(args.arch, vocab_size=actual_vocab, seq_len=seq)
    if resume_meta:
        # Never silently mix architectures on resume (strict=False below
        # would otherwise load a partial state dict without complaint).
        resume_arch_version = str((resume_meta.get("config") or {}).get("architecture_version") or "")
        if resume_arch_version and resume_arch_version != config.architecture_version:
            print(
                f"ERROR: resume checkpoint architecture_version={resume_arch_version!r} "
                f"!= --arch {args.arch} ({config.architecture_version!r}); refusing to mix architectures",
                flush=True,
            )
            return 2
    model = Veyra007ForCausalLM(config)
    params = model.num_parameters()
    assert params == config.param_estimate(), (params, config.param_estimate())
    print(f"arch={args.arch} params={params:,} active_per_token={config.active_params_per_token():,}", flush=True)

    if resume_meta:
        from safetensors.torch import load_file

        state = load_file(str(workdir / "resume" / "model.safetensors"))
        incompatible = model.load_state_dict(state, strict=False)
        print(f"resume weights loaded missing={list(incompatible.missing_keys)} unexpected={list(incompatible.unexpected_keys)}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler_state = None
    if resume_opt_path is not None:
        try:
            opt.load_state_dict(torch.load(str(resume_opt_path), map_location="cpu", weights_only=False))
            print("resume optimizer state restored", flush=True)
        except Exception as exc:  # noqa: BLE001 - weights-only resume is still valid
            print(f"WARNING: optimizer resume failed ({exc}); continuing weights-only", flush=True)
        # Scheduler position lives in checkpoint metadata (not optimizer.pt).
        scheduler_state = (resume_meta.get("training") or {}).get("scheduler_state")
        if not isinstance(scheduler_state, dict):
            scheduler_state = None
    steps_to_run = args.steps
    if args.target_steps > 0:
        steps_to_run = max(0, args.target_steps - prior_steps)
    print(f"prior_steps={prior_steps} steps_to_run={steps_to_run} target={args.target_steps or 'n/a'} batch_size={args.batch_size}", flush=True)
    rng = random.Random(42)
    model.train()
    losses: list[float] = []
    step_t0 = time.time()
    # Shuffled epoch iteration without replacement (WP58): each optimizer
    # step consumes the next ``batch_size`` windows; epochs repeat the slice
    # only after every window was seen once. ``touched_windows`` (this run)
    # and ``cumulative_touched`` (across resumes of the identical slice,
    # WP61) record the exact window sets trained on, so the stream record
    # cursor advances only over documents whose windows were all touched
    # (WP60) -- a token-prefix cursor would wrongly skip untrained
    # documents under shuffling. The shuffle seed includes prior_steps so
    # resumed runs do not depend on retraining an identical subset.
    window_seed = 42 + int(prior_steps)
    cumulative_touched: set[int] = set()
    if args.stream_corpus:
        cumulative_touched = cumulative_touched_windows(
            (resume_meta.get("training") or {}) if resume_meta else None,
            offset=corpus_offset_used,
            loaded_cursor=corpus_loaded_cursor_records,
            tokens_loaded=len(ids),
            num_windows=len(chunks),
        )
    window_order = remaining_window_order(len(chunks), cumulative_touched, window_seed)
    if not window_order:  # slice epoch already complete: start a fresh epoch order
        window_order = shuffled_window_order(len(chunks), window_seed)
    if cumulative_touched:
        print(
            f"epoch resume: {len(cumulative_touched)} windows already touched on this slice; "
            f"training {len(window_order)} remaining first",
            flush=True,
        )
    window_cursor = 0
    touched_windows: set[int] = set()
    tokens_processed = 0
    scheduler_step = int(scheduler_state.get("step", prior_steps)) if isinstance(scheduler_state, dict) else prior_steps
    periodic = PeriodicCheckpointer(
        workdir,
        upload_repo=args.upload_repo,
        upload_enabled=not args.no_upload,
        out_subdir=out_subdir,
    )
    tokenizer_config_text = json.dumps(
        {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "eos_token": "</s>",
            "pad_token": "<pad>",
            "bos_token": "<s>",
            "unk_token": "<unk>",
            "chat_template": (
                "{% for m in messages %}<|" + "{{ m.role }}|>" + "{{ m.content }}"
                + "<|eot|>\n{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"
            ),
        },
        indent=2,
    )
    for step in range(steps_to_run):
        if window_cursor >= len(window_order):
            window_order = shuffled_window_order(len(chunks), window_seed + step)
            window_cursor = 0
        batch_indices = []
        for _ in range(args.batch_size):
            if window_cursor >= len(window_order):
                window_order = shuffled_window_order(len(chunks), window_seed + step)
                window_cursor = 0
            idx = window_order[window_cursor]
            window_cursor += 1
            batch_indices.append(idx)
            touched_windows.add(int(idx))
            cumulative_touched.add(int(idx))
        batch_windows = [chunks[i] for i in batch_indices]
        x = torch.tensor(batch_windows, dtype=torch.long)
        y = torch.tensor([w[1:] + [eos_id] for w in batch_windows], dtype=torch.long)
        # Warmup-cosine LR for this optimizer step (schedule length counts
        # cumulative steps so resumed runs continue the same schedule).
        global_step = prior_steps + step
        for group in opt.param_groups:
            group["lr"] = warmup_cosine_lr(
                global_step,
                total_steps=max(1, prior_steps + steps_to_run),
                warmup_steps=args.warmup_steps,
                peak_lr=args.lr,
                min_lr_ratio=args.min_lr_ratio,
            )
        loss = model.compute_loss((x, y))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        scheduler_step = global_step + 1
        tokens_processed += len(batch_windows) * seq
        losses.append(float(loss.detach()))
        if (step + 1) % 10 == 0 or step == 0:
            print(f"step {step+1}/{steps_to_run} loss={losses[-1]:.4f} elapsed={time.time()-step_t0:.1f}s rss_mb={_rss_mb()}", flush=True)
        if args.save_interval > 0 and (step + 1) % args.save_interval == 0 and step + 1 < steps_to_run:
            current_cursor = cursor_after_touched_windows(
                offset=corpus_offset_used,
                record_spans=record_spans,
                document_spans=document_spans,
                touched_windows=cumulative_touched,
                seq_len=seq,
            ) if args.stream_corpus else corpus_cursor_records
            current_scheduler_state = {
                "step": scheduler_step,
                "total_steps": prior_steps + steps_to_run,
                "warmup_steps": args.warmup_steps,
                "peak_lr": args.lr,
                "min_lr_ratio": args.min_lr_ratio,
                "lr_schedule": "warmup_cosine" if args.warmup_steps > 0 else "constant",
            }
            periodic_fields = corpus_metadata_fields(
                source if args.stream_corpus else None,
                license_review_ref=license_review_ref,
                cursor_records=current_cursor,
                bytes_kept_this_run=corpus_bytes_kept_this_run,
                prior_bytes_kept=prior_bytes_kept if args.stream_corpus else 0,
                actual_vocab=actual_vocab,
                tokenizer_sha256=tok_sha,
            )
            periodic_metadata = periodic.build_metadata(
                config,
                actual_vocab=actual_vocab,
                tokenizer_sha256=tok_sha,
                corpus_fields=periodic_fields,
                training={
                    "source": "free remote CPU training (GitHub-hosted runner, free public-repo minutes)",
                    "corpus_bytes": corpus_size_for_meta,
                    "tokens_loaded": len(ids),
                    "tokens_processed": tokens_processed,
                    "tokens_processed_this_run": tokens_processed,
                    "windows_touched_this_run": len(touched_windows),
                    "windows_touched_cumulative": sorted(cumulative_touched),
                    "corpus_bytes_at_cursor_this_run": prefix_bytes_at_cursor(
                        record_spans, record_bytes, current_cursor
                    ) if args.stream_corpus else 0,
                    "batch_size": args.batch_size,
                    "scheduler_state": current_scheduler_state,
                    "lr": args.lr,
                    "steps": prior_steps + step + 1,
                    "steps_this_run": step + 1,
                    "prior_steps": prior_steps,
                    "seq_len": seq,
                    "final_loss": losses[-1],
                    "mean_loss_last_10": sum(losses[-10:]) / min(10, len(losses)),
                    "wall_time_s": round(time.time() - started, 1),
                    "periodic_checkpoint": True,
                    **periodic_fields,
                    "stream_corpus": bool(args.stream_corpus),
                    "corpus_offset": corpus_offset_used,
                    "corpus_loaded_cursor_records": corpus_loaded_cursor_records,
                    "corpus_max_mb": args.corpus_max_mb if args.stream_corpus else None,
                    "stream_stats": corpus_stats,
                },
            )
            periodic_notice = None
            if args.stream_corpus:
                periodic_notice = build_notice(
                    source,
                    license_review_ref=license_review_ref,
                    cursor_records=current_cursor,
                    bytes_kept=int(periodic_fields["corpus_bytes_kept"]),
                )
            periodic.save_and_upload(
                model,
                opt,
                periodic_metadata,
                tok_path,
                tokenizer_config_text,
                notice_text=periodic_notice,
                history={
                    "prior_steps": prior_steps,
                    "cumulative_steps": prior_steps + step + 1,
                    "losses": losses,
                    "final_loss": losses[-1],
                    **periodic_fields,
                    "corpus_offset": corpus_offset_used,
                    "corpus_loaded_cursor_records": corpus_loaded_cursor_records,
                    "tokens_processed": tokens_processed,
                    "scheduler_state": current_scheduler_state,
                    "stream_corpus": bool(args.stream_corpus),
                    "stream_stats": corpus_stats,
                    "tokens_loaded": len(ids),
                    "periodic_checkpoint": True,
                },
            )
            print(f"periodic checkpoint saved+uploaded at cumulative step {prior_steps + step + 1}", flush=True)

    cumulative_steps = prior_steps + len(losses)
    final_cursor = cursor_after_touched_windows(
        offset=corpus_offset_used,
        record_spans=record_spans,
        document_spans=document_spans,
        touched_windows=cumulative_touched,
        seq_len=seq,
    ) if args.stream_corpus else corpus_cursor_records
    final_scheduler_state = {
        "step": scheduler_step,
        "total_steps": prior_steps + steps_to_run,
        "warmup_steps": args.warmup_steps,
        "peak_lr": args.lr,
        "min_lr_ratio": args.min_lr_ratio,
        "lr_schedule": "warmup_cosine" if args.warmup_steps > 0 else "constant",
    }

    out_dir = workdir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_fields = corpus_metadata_fields(
        source if args.stream_corpus else None,
        license_review_ref=license_review_ref,
        cursor_records=final_cursor,
        bytes_kept_this_run=corpus_bytes_kept_this_run,
        prior_bytes_kept=prior_bytes_kept if args.stream_corpus else 0,
        actual_vocab=actual_vocab,
        tokenizer_sha256=tok_sha,
    )
    save_safetensors_checkpoint(
        out_dir,
        model,
        {
            "architecture_version": "veyra-007",
            "model_id": out_subdir,
            "config": config.to_dict(),
            "vocab_size": actual_vocab,
            "actual_vocab": actual_vocab,
            "tokenizer_sha256": tok_sha,
            **corpus_fields,
            "training": {
                "source": "free remote CPU training (GitHub-hosted runner, free public-repo minutes)",
                "corpus_bytes": corpus_size_for_meta,
                "tokens_loaded": len(ids),
                "tokens_processed": tokens_processed,
                "tokens_processed_this_run": tokens_processed,
                "windows_touched_this_run": len(touched_windows),
                "windows_touched_cumulative": sorted(cumulative_touched),
                "corpus_bytes_at_cursor_this_run": prefix_bytes_at_cursor(
                    record_spans, record_bytes, final_cursor
                ) if args.stream_corpus else 0,
                "batch_size": args.batch_size,
                "scheduler_state": final_scheduler_state,
                "lr": args.lr,
                "steps": cumulative_steps,
                "steps_this_run": len(losses),
                "prior_steps": prior_steps,
                "seq_len": seq,
                "final_loss": losses[-1] if losses else None,
                "mean_loss_last_10": sum(losses[-10:]) / min(10, len(losses)) if losses else None,
                "wall_time_s": round(time.time() - started, 1),
                **corpus_fields,
                "stream_corpus": bool(args.stream_corpus),
                "corpus_offset": corpus_offset_used,
                "corpus_loaded_cursor_records": corpus_loaded_cursor_records,
                "corpus_max_mb": args.corpus_max_mb if args.stream_corpus else None,
                "stream_stats": corpus_stats,
            },
        },
        overwrite=True,
    )
    shutil.copy2(tok_path, out_dir / "tokenizer.json")
    torch.save(opt.state_dict(), out_dir / "optimizer.pt")
    (out_dir / "training_history.json").write_text(
        json.dumps(
            {
                "prior_steps": prior_steps,
                "cumulative_steps": cumulative_steps,
                "losses": losses,
                "final_loss": losses[-1] if losses else None,
                **corpus_fields,
                "corpus_offset": corpus_offset_used,
                "corpus_loaded_cursor_records": corpus_loaded_cursor_records,
                "tokens_processed": tokens_processed,
                "scheduler_state": final_scheduler_state,
                "batch_size": args.batch_size,
                "stream_corpus": bool(args.stream_corpus),
                "stream_stats": corpus_stats,
                "tokens_loaded": len(ids),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    notice_text = build_notice(
        source if args.stream_corpus else None,
        license_review_ref=license_review_ref,
        cursor_records=final_cursor,
        bytes_kept=int(corpus_fields["corpus_bytes_kept"]),
    )
    write_notice_files(out_dir, notice_text)
    print(f"wrote NOTICE/data-attribution.txt (corpus_cursor_records={final_cursor})", flush=True)
    (out_dir / "tokenizer_config.json").write_text(tokenizer_config_text, encoding="utf-8")
    manifest = {
        p.relative_to(out_dir).as_posix(): {"sha256": _sha256(p), "bytes": p.stat().st_size}
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    (out_dir / "manifest.json").write_text(json.dumps({"files": manifest}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"params": params, "actual_vocab": actual_vocab, "losses_tail": losses[-5:],
                      "corpus_source": corpus_fields["corpus_source"],
                      "corpus_cursor_records": final_cursor,
                      "corpus_loaded_cursor_records": corpus_loaded_cursor_records,
                      "tokens_processed": tokens_processed,
                      "corpus_bytes_kept": corpus_fields["corpus_bytes_kept"],
                      "out_dir": str(out_dir), "files": sorted(manifest)}, indent=2), flush=True)

    if not args.no_upload:
        token = os.environ.get("SOREN_UPLOAD_TOKEN") or os.environ.get("HF_TOKEN", "")
        if not token:
            print("ERROR: HF_TOKEN secret required for upload", flush=True)
            return 3
        env = dict(os.environ)
        env["HF_TOKEN"] = token
        for path in _upload_order(out_dir):
            if path.is_file():
                rel = path.relative_to(out_dir).as_posix()
                run_upload_with_retries(
                    ["hf", "upload", args.upload_repo, str(path), f"{out_subdir}/{rel}",
                     "--repo-type", "model", "--commit-message", "Soren MoE/125M free remote CPU training (WP45+WP64)"],
                    env=env,
                )
                print(f"uploaded {out_subdir}/{rel}", flush=True)
    print(f"DONE wall_time_s={time.time()-started:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
