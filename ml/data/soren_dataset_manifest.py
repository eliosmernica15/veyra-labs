#!/usr/bin/env python3
"""Reproducible Soren dataset manifests (schema v1) and dataset integrity checks.

Implements section 3 of ``docs/soren/SOREN_SCHEMAS.md``:

* :func:`build_manifest` assembles a deterministic ``soren.dataset_manifest.v1``
  payload; embedded reports and the license matrix are hashed over canonical
  JSON so the manifest depends on the data, never on dict ordering.
* :func:`check_split_isolation` detects identical and near-duplicate documents
  shared between splits (document level, never chunk level).
* :func:`check_contamination` reports n-gram overlap between training text and
  held-out benchmark text.
* :func:`tokenizer_round_trip` verifies Unicode / whitespace losslessness using
  the tokenizer loader conventions of ``ml/data/prepare.py``. An unavailable
  tokenizer is reported as a problem, never as success.
* :func:`write_manifest` writes atomically and re-verifies what it wrote;
  :func:`verify_manifest` re-hashes the file and validates the schema.

Nothing here mutates datasets: inputs are read only and every digest is
computed from the data itself.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence

from ml.data.withdrawal import document_sha256

SCHEMA = "soren.dataset_manifest.v1"
CANONICAL_SPLITS = ("train", "validation", "test", "challenge")

DEFAULT_NEAR_DUP_NGRAM_SIZE = 5
DEFAULT_NEAR_DUP_JACCARD = 0.8
DEFAULT_CONTAMINATION_NGRAM = 13

_SHA256_HEX = re.compile(r"[a-f0-9]{64}\Z")
_PLACEHOLDER = re.compile(r"^<.*>$|^(unknown|tbd|todo)$", re.IGNORECASE)
_WORD = re.compile(r"\w+")

_MANIFEST_KEYS = frozenset({
    "schema",
    "dataset_id",
    "revision",
    "sources",
    "splits",
    "dedup_report_sha256",
    "contamination_report_sha256",
    "token_count_by_domain",
    "license_matrix_sha256",
})
_SOURCE_KEYS = frozenset({"uri", "license", "sha256"})
_SHA_FIELDS = ("dedup_report_sha256", "contamination_report_sha256", "license_matrix_sha256")


# ---------------------------------------------------------------------------
# Canonical JSON and digest helpers
# ---------------------------------------------------------------------------


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical UTF-8 JSON: sorted keys, no insignificant whitespace, no NaN."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_HEX.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase hex SHA-256, got {value!r}")
    return value


def _require_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _require_identity(name: str, value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is required")
    if _PLACEHOLDER.match(text):
        raise ValueError(f"{name} must not be a placeholder ({text!r})")
    return text


def _require_ngram_size(value: Any, name: str = "n") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _digest_of(value: Any, name: str) -> str:
    """Hash a report/matrix: raw bytes directly, 64-hex strings as-is, objects canonically."""
    if value is None:
        raise ValueError(f"{name} is required")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return _sha256_bytes(bytes(value))
    if isinstance(value, str):
        if _SHA256_HEX.fullmatch(value):
            return value  # already a digest, e.g. produced by an earlier run
        return _sha256_bytes(value.encode("utf-8"))
    try:
        payload = canonical_json_bytes(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not JSON-serializable: {exc}") from exc
    return _sha256_bytes(payload)


# ---------------------------------------------------------------------------
# Dataset manifest v1
# ---------------------------------------------------------------------------


def _coerce_sources(
    sources: Any,
    dataset_id: str | None,
    revision: str | None,
) -> tuple[Any, Any, list[Any]]:
    """Accept a source list, or a mapping carrying identity plus ``items``."""
    if isinstance(sources, Mapping):
        unknown = sorted(set(sources) - {"dataset_id", "revision", "items"})
        if unknown:
            raise ValueError(
                f"unknown sources mapping keys: {', '.join(map(str, unknown))}; "
                "allowed: dataset_id, revision, items"
            )
        if "items" not in sources:
            raise ValueError(
                "sources mapping must contain 'items' (or pass a plain list of source records)"
            )
        if dataset_id is None:
            dataset_id = sources.get("dataset_id")
        if revision is None:
            revision = sources.get("revision")
        sources = sources["items"]
    return dataset_id, revision, list(sources)


def _normalize_sources(sources: Iterable[Any]) -> list[dict[str, str]]:
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(sources):
        if not isinstance(item, Mapping):
            raise ValueError(f"sources[{index}] must be an object, got {type(item).__name__}")
        unknown = sorted(set(item) - _SOURCE_KEYS)
        if unknown:
            raise ValueError(
                f"sources[{index}] has unknown keys: {', '.join(map(str, unknown))}; "
                f"allowed: {', '.join(sorted(_SOURCE_KEYS))}"
            )
        uri = str(item.get("uri") or "").strip()
        license_name = str(item.get("license") or "").strip()
        if not uri:
            raise ValueError(f"sources[{index}] is missing uri")
        if uri in seen:
            raise ValueError(f"duplicate source uri: {uri}")
        seen.add(uri)
        if not license_name:
            raise ValueError(f"sources[{index}] ({uri}) is missing license")
        if _PLACEHOLDER.match(license_name):
            raise ValueError(f"sources[{index}] ({uri}) has a placeholder license ({license_name!r})")
        normalized.append({
            "uri": uri,
            "license": license_name,
            "sha256": _require_sha256(item.get("sha256"), f"sources[{index}].sha256"),
        })
    if not normalized:
        raise ValueError("at least one source is required")
    return sorted(normalized, key=lambda entry: entry["uri"])


def _normalize_splits(splits: Any) -> dict[str, int]:
    if not isinstance(splits, Mapping):
        raise ValueError(f"splits must be an object, got {type(splits).__name__}")
    unknown = sorted(set(splits) - set(CANONICAL_SPLITS))
    missing = [name for name in CANONICAL_SPLITS if name not in splits]
    if unknown:
        raise ValueError(
            f"unknown split names: {', '.join(map(str, unknown))}; "
            f"allowed: {', '.join(CANONICAL_SPLITS)}"
        )
    if missing:
        raise ValueError(f"missing split counts: {', '.join(missing)}")
    return {name: _require_count(splits[name], f"splits.{name}") for name in CANONICAL_SPLITS}


def _normalize_token_counts(token_counts: Any) -> dict[str, int]:
    if not isinstance(token_counts, Mapping):
        raise ValueError(f"token_counts must be an object, got {type(token_counts).__name__}")
    normalized: dict[str, int] = {}
    for domain, count in token_counts.items():
        name = str(domain).strip()
        if not name:
            raise ValueError("token_counts contains an empty domain name")
        if name in normalized:
            raise ValueError(f"token_counts contains duplicate domain {name!r}")
        normalized[name] = _require_count(count, f"token_counts.{name}")
    return {name: normalized[name] for name in sorted(normalized)}


def build_manifest(
    sources: Any,
    splits: Mapping[str, int],
    dedup_report: Any,
    contamination_report: Any,
    token_counts: Mapping[str, int],
    license_matrix: Any,
    *,
    dataset_id: str | None = None,
    revision: str | None = None,
    ledger: Any = None,
    documents: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic ``soren.dataset_manifest.v1`` payload.

    ``sources`` is a sequence of ``{"uri", "license", "sha256"}`` records, or a
    mapping ``{"dataset_id", "revision", "items"}`` when the identity travels
    with the sources. ``dataset_id``/``revision`` keyword arguments override the
    mapping. ``dedup_report``, ``contamination_report`` and ``license_matrix``
    may be JSON-serializable objects (hashed over canonical JSON), raw bytes, or
    an existing lowercase hex SHA-256 digest.

    When ``ledger`` (a :class:`ml.data.withdrawal.WithdrawalLedger`) is given,
    :func:`check_withdrawals` rejects any withdrawn source or document before
    the manifest is assembled. ``documents`` may be passed as an optional
    document-level denylist check; it is never written into the manifest.
    """
    dataset_id, revision, source_items = _coerce_sources(sources, dataset_id, revision)
    if ledger is not None:
        findings = check_withdrawals(source_items, documents, ledger=ledger)
        if findings:
            raise ValueError("withdrawn content in dataset: " + "; ".join(findings))
    manifest = {
        "schema": SCHEMA,
        "dataset_id": _require_identity("dataset_id", dataset_id),
        "revision": _require_identity("revision", revision),
        "sources": _normalize_sources(source_items),
        "splits": _normalize_splits(splits),
        "dedup_report_sha256": _digest_of(dedup_report, "dedup_report"),
        "contamination_report_sha256": _digest_of(contamination_report, "contamination_report"),
        "token_count_by_domain": _normalize_token_counts(token_counts),
        "license_matrix_sha256": _digest_of(license_matrix, "license_matrix"),
    }
    return manifest


def validate_manifest(manifest: Any) -> None:
    """Raise ``ValueError`` unless ``manifest`` is a complete, consistent v1 payload."""
    if not isinstance(manifest, Mapping):
        raise ValueError(f"manifest must be an object, got {type(manifest).__name__}")
    missing = sorted(_MANIFEST_KEYS - set(manifest))
    unknown = sorted(set(manifest) - _MANIFEST_KEYS)
    if missing:
        raise ValueError(f"manifest is missing fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"manifest has unknown fields: {', '.join(map(str, unknown))}")
    if manifest["schema"] != SCHEMA:
        raise ValueError(f"manifest.schema must be {SCHEMA!r}, got {manifest['schema']!r}")
    _require_identity("dataset_id", manifest["dataset_id"])
    _require_identity("revision", manifest["revision"])
    sources = _normalize_sources(manifest["sources"])
    if sources != list(manifest["sources"]):
        raise ValueError("manifest.sources must be unique and sorted by uri")
    if _normalize_splits(manifest["splits"]) != dict(manifest["splits"]):
        raise ValueError("manifest.splits is invalid")
    for name in _SHA_FIELDS:
        _require_sha256(manifest[name], name)
    if _normalize_token_counts(manifest["token_count_by_domain"]) != dict(manifest["token_count_by_domain"]):
        raise ValueError("manifest.token_count_by_domain is invalid")


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """SHA-256 over the canonical JSON form of a validated manifest."""
    validate_manifest(manifest)
    return _sha256_bytes(canonical_json_bytes(manifest))


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> str:
    """Atomically write a manifest in canonical form, verify it, return its SHA-256.

    The file is written to the same directory, fsynced and ``os.replace``d, so a
    crash never leaves a partial manifest behind. The written bytes are exactly
    the canonical JSON, so the file digest equals :func:`manifest_sha256`.
    """
    validate_manifest(manifest)
    payload = canonical_json_bytes(manifest)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    written = destination.read_bytes()
    if written != payload:
        raise RuntimeError(f"dataset manifest verification failed after write: {destination}")
    return verify_manifest(destination, _sha256_bytes(payload))


def verify_manifest(path: str | Path, expected_sha256: str | None = None) -> str:
    """Re-hash and validate a manifest file; return its SHA-256.

    Raises ``ValueError`` for a missing file, invalid JSON, a schema violation,
    a non-canonical file, or a digest mismatch against ``expected_sha256``
    (the value recorded in a release/job record). Never trusts the file's
    contents for its own integrity.
    """
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"dataset manifest not found: {source}")
    raw = source.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"dataset manifest {source} is not valid UTF-8 JSON: {exc}") from exc
    validate_manifest(payload)
    canonical = canonical_json_bytes(payload)
    if raw != canonical:
        raise ValueError(
            f"dataset manifest {source} is not in canonical form; rewrite it with write_manifest()"
        )
    digest = _sha256_bytes(raw)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"dataset manifest digest mismatch for {source}: "
            f"expected {expected_sha256}, got {digest} (file may have been tampered with)"
        )
    return digest


# ---------------------------------------------------------------------------
# Split isolation and benchmark contamination
# ---------------------------------------------------------------------------


def _document_text(document: Any) -> str:
    if isinstance(document, str):
        return document
    if isinstance(document, Mapping):
        for key in ("text", "content"):
            if key in document:
                return str(document[key])
        raise TypeError(
            f"document mapping must contain 'text' or 'content', got keys {sorted(map(str, document))}"
        )
    raise TypeError(f"document must be text or a mapping, got {type(document).__name__}")


def _document_label(split: str, index: int, document: Any) -> str:
    label = f"{split}[{index}]"
    if isinstance(document, Mapping) and document.get("doc_id"):
        label += f":{document['doc_id']}"
    return label


def check_withdrawals(
    sources: Any,
    documents: Iterable[Any] | None = None,
    *,
    ledger: Any,
) -> list[str]:
    """Report sources or documents on a withdrawal ledger's denylist.

    ``sources`` accepts the same forms as :func:`build_manifest` (a list of
    ``{"uri", "license", "sha256"}`` records or a sources mapping with
    ``items``). ``documents`` is an optional iterable of document objects or
    plain text; each is checked by its ``normalized_content_sha256`` (or text
    normalized the same way). Returns human-readable findings; empty means
    clean. Never deletes or modifies any file.
    """
    if ledger is None or getattr(ledger, "denylist", None) is None:
        raise ValueError("a withdrawal ledger is required (with a denylist)")
    deny = frozenset(ledger.denylist)
    findings: list[str] = []

    _dataset_id, _revision, source_items = _coerce_sources(sources, None, None)
    for index, item in enumerate(source_items):
        if not isinstance(item, Mapping):
            raise ValueError(f"sources[{index}] must be an object, got {type(item).__name__}")
        digest = item.get("sha256")
        if digest in deny:
            findings.append(
                f"withdrawn source: {item.get('uri', f'sources[{index}]')} "
                f"(sha256 {digest})"
            )

    if documents is not None:
        if isinstance(documents, (str, bytes, Mapping)):
            raise TypeError(
                f"documents must be an iterable of documents, not {type(documents).__name__}"
            )
        for index, document in enumerate(documents):
            digest = document_sha256(document, f"documents[{index}]")
            if digest in deny:
                label = _document_label("documents", index, document) if isinstance(document, Mapping) else f"documents[{index}]"
                findings.append(f"withdrawn document: {label} (sha256 {digest})")
    return findings


def _ngram_hashes(text: str, n: int) -> set[str]:
    tokens = _WORD.findall(text.casefold())
    if len(tokens) < n:
        if not tokens:
            return set()
        return {_sha256_bytes(" ".join(tokens).encode("utf-8"))}
    return {
        _sha256_bytes(" ".join(tokens[i:i + n]).encode("utf-8"))
        for i in range(len(tokens) - n + 1)
    }


def check_split_isolation(
    documents_by_split: Mapping[str, Sequence[Any]],
    *,
    ngram_size: int = DEFAULT_NEAR_DUP_NGRAM_SIZE,
    jaccard_threshold: float = DEFAULT_NEAR_DUP_JACCARD,
) -> list[str]:
    """Report identical or near-duplicate documents shared between splits.

    Documents are compared whole (never chunks), split by split. A document is
    a string or a mapping with ``text``/``content`` (and an optional
    ``doc_id``). Exact duplicates are compared on whitespace-normalized text;
    near-duplicates use Jaccard similarity over hashed word n-grams, reported
    when ``jaccard >= jaccard_threshold``. Duplicates inside one split are a
    deduplication concern, not an isolation problem, and are not reported.

    Returns a list of human-readable findings; an empty list means clean.
    """
    if not isinstance(documents_by_split, Mapping):
        raise TypeError(
            f"documents_by_split must be a mapping, got {type(documents_by_split).__name__}"
        )
    _require_ngram_size(ngram_size, "ngram_size")
    if (
        isinstance(jaccard_threshold, bool)
        or not isinstance(jaccard_threshold, (int, float))
        or not 0 < jaccard_threshold <= 1
    ):
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold!r}")

    prepared: dict[str, list[dict[str, Any]]] = {}
    for raw_name, documents in documents_by_split.items():
        split = str(raw_name)
        if isinstance(documents, (str, bytes, Mapping)):
            raise TypeError(
                f"documents for split {split!r} must be a sequence, "
                f"not {type(documents).__name__}"
            )
        entries: list[dict[str, Any]] = []
        for index, document in enumerate(documents):
            text = _document_text(document)
            normalized = " ".join(text.split())
            entries.append({
                "label": _document_label(split, index, document),
                "exact": _sha256_bytes(normalized.encode("utf-8")),
                "ngrams": _ngram_hashes(text, ngram_size),
            })
        prepared[split] = entries

    findings: list[str] = []
    names = sorted(prepared)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1:]:
            for left in prepared[left_name]:
                for right in prepared[right_name]:
                    if left["exact"] == right["exact"]:
                        findings.append(
                            f"exact duplicate across splits: {left['label']} == {right['label']}"
                        )
                        continue
                    left_ngrams, right_ngrams = left["ngrams"], right["ngrams"]
                    if not left_ngrams or not right_ngrams:
                        continue
                    smaller, larger = sorted((len(left_ngrams), len(right_ngrams)))
                    # Jaccard <= min(|A|, |B|) / max(|A|, |B|), so skip impossible pairs.
                    if smaller / larger < jaccard_threshold:
                        continue
                    shared = len(left_ngrams & right_ngrams)
                    if not shared:
                        continue
                    score = shared / len(left_ngrams | right_ngrams)
                    if score >= jaccard_threshold:
                        findings.append(
                            f"near-duplicate across splits: {left['label']} ~ {right['label']} "
                            f"(jaccard={score:.3f} >= {jaccard_threshold:.2f}, ngram_size={ngram_size})"
                        )
    return findings


def check_contamination(
    train_texts: Iterable[Any],
    benchmark_texts: Iterable[Any],
    n: int = DEFAULT_CONTAMINATION_NGRAM,
) -> list[str]:
    """Report n-gram overlap between training documents and held-out benchmarks.

    Texts are whitespace-tokenized, casefolded and hashed in ``n``-token windows
    (the same normalization as ``ml/data/filters.py``). Each finding names the
    training document index, the benchmark document index and the number of
    shared n-grams; benchmark content itself is never copied into the report.
    Returns an empty list when there is no overlap (or no benchmark text).
    """
    _require_ngram_size(n, "n")
    for name, texts in (("train_texts", train_texts), ("benchmark_texts", benchmark_texts)):
        if isinstance(texts, (str, bytes, Mapping)):
            raise TypeError(f"{name} must be an iterable of documents, not a single {type(texts).__name__}")
    train_documents = [_document_text(text) for text in train_texts]
    benchmark_documents = [_document_text(text) for text in benchmark_texts]

    benchmark_ngrams: dict[str, set[int]] = {}
    for index, text in enumerate(benchmark_documents):
        for ngram in _ngram_hashes(text, n):
            benchmark_ngrams.setdefault(ngram, set()).add(index)

    findings: list[str] = []
    known = set(benchmark_ngrams)
    for index, text in enumerate(train_documents):
        overlap = _ngram_hashes(text, n) & known
        if not overlap:
            continue
        shared_by_benchmark: dict[int, int] = {}
        for ngram in overlap:
            for benchmark_index in benchmark_ngrams[ngram]:
                shared_by_benchmark[benchmark_index] = shared_by_benchmark.get(benchmark_index, 0) + 1
        for benchmark_index in sorted(shared_by_benchmark):
            findings.append(
                f"contamination: train[{index}] shares {shared_by_benchmark[benchmark_index]} "
                f"{n}-gram(s) with benchmark[{benchmark_index}]"
            )
    return findings


# ---------------------------------------------------------------------------
# Tokenizer round-trip
# ---------------------------------------------------------------------------


def _load_tokenizer_for_round_trip(tokenizer_path: Path):
    """Load a tokenizer the same way ``ml/data/prepare.py`` does (release dir or bare file)."""
    from ml.tokenizer.artifacts import load_tokenizer_release, sha256_file
    from ml.tokenizer.train_tokenizer import load_tokenizer

    if (tokenizer_path.parent / "manifest.json").is_file():
        tokenizer, _manifest = load_tokenizer_release(
            tokenizer_path.parent, expected_fingerprint=sha256_file(tokenizer_path)
        )
        return tokenizer
    return load_tokenizer(tokenizer_path)


def _first_difference(expected: str, actual: str) -> str:
    limit = min(len(expected), len(actual))
    index = next((i for i in range(limit) if expected[i] != actual[i]), limit)
    return (
        f"first difference at char {index}: "
        f"expected {expected[index:index + 12]!r}, got {actual[index:index + 12]!r}"
    )


def tokenizer_round_trip(tokenizer_path: str | Path, samples: Iterable[str]) -> list[str]:
    """Report Unicode/whitespace round-trip problems for a tokenizer.

    Encodes each sample twice (determinism) and decodes it back, comparing to
    the original text exactly. An unavailable or unloadable tokenizer yields a
    single clear "skipped" finding - this function never reports success for a
    check it did not run. Returns an empty list only when every sample passed.
    """
    path = Path(tokenizer_path)
    if not path.is_file():
        return [f"tokenizer unavailable: {path} does not exist; round-trip check skipped"]
    try:
        tokenizer = _load_tokenizer_for_round_trip(path)
    except Exception as exc:  # invalid artifact, manifest mismatch, missing lib, ...
        return [
            f"tokenizer unavailable: could not load {path}: {exc}; round-trip check skipped"
        ]

    sample_list = list(samples)
    if not sample_list:
        return ["no samples provided; round-trip check skipped"]

    problems: list[str] = []
    for index, sample in enumerate(sample_list):
        if not isinstance(sample, str):
            problems.append(f"sample {index}: not a string ({type(sample).__name__})")
            continue
        try:
            first = tokenizer.encode(sample, add_special_tokens=False).ids
            second = tokenizer.encode(sample, add_special_tokens=False).ids
        except Exception as exc:
            problems.append(f"sample {index}: encoding failed: {exc}")
            continue
        if first != second:
            problems.append(f"sample {index}: encoding is not deterministic across two runs")
            continue
        try:
            decoded = tokenizer.decode(first, skip_special_tokens=False)
        except Exception as exc:
            problems.append(f"sample {index}: decoding failed: {exc}")
            continue
        if decoded != sample:
            problems.append(
                f"sample {index}: round-trip mismatch ({len(first)} tokens): "
                + _first_difference(sample, decoded)
            )
    return problems
