"""Soren 32k tokenizer training pipeline (master plan WP41 / section 7.4).

Trains a lossless ByteLevel BPE tokenizer (via
:func:`ml.tokenizer.train_tokenizer.train_tokenizer`) carrying all ten chat
special tokens from ``ml/tokenizer/schema.py`` at their stable IDs 0..9,
publishes a versioned release with a SHA-256 manifest via
``ml/tokenizer/artifacts.py``, and verifies Unicode/whitespace round-trip
losslessness plus ``vocab_size`` agreement with a Soren model config.

Honesty rule: a BPE trainer can only use as many merges as the corpus
supports (``min_frequency=2``), so the *actual* vocabulary may be smaller
than the requested one. This module always reports requested vs. actual and
never pads or fabricates a 32768 vocabulary from a small corpus. The
production 32k tokenizer therefore requires the licensed Phase-6 corpus;
running this pipeline on repo-local text is a pipeline proof only.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

from tokenizers import Tokenizer, __version__ as tokenizers_version

from ml.tokenizer.artifacts import (
    DEFAULT_VALIDATION_SAMPLES,
    SOREN_SPECIAL_TOKENS,
    load_tokenizer_release,
    publish_tokenizer_release,
    sha256_file,
)
from ml.tokenizer.train_tokenizer import load_tokenizer, train_tokenizer

# Schema order (docs/TOKENIZER.md): </s>=0, <pad>=1, <unk>=2, <s>=3,
# <|system|>=4, <|user|>=5, <|assistant|>=6, <|tool_call|>=7,
# <|tool_result|>=8, <|eot|>=9.
EXPECTED_SPECIAL_TOKEN_IDS: dict[str, int] = {
    token: index for index, token in enumerate(SOREN_SPECIAL_TOKENS)
}

CORPUS_SUFFIXES = frozenset({".txt", ".md", ".py"})

SOREN_VALIDATION_SAMPLES: tuple[str, ...] = DEFAULT_VALIDATION_SAMPLES + (
    # code (indentation, tabs, f-strings)
    "def greet(name: str) -> str:\n\treturn f'Hello, {name}!'\n\nclass Calc:\n    def add(self, a: int, b: int) -> int:\n        return a + b\n",
    # math / numbers
    "∑_{i=1}^{n} i = n*(n+1)/2; ∫_0^∞ e^{-x^2} dx = √π/2 ≈ 0.8862269254527579; x^2 + 2x + 1 = (x+1)^2; 2026-12-26",
    "∀x ∈ ℝ: x ≥ 0 ⇒ √x ≥ 0; ∂f/∂x = 2x + √5; π ≈ 3.141592653589793",
    # multilingual
    "Përshëndetje! Καλημέρα κόσμε! こんにちは世界！ مرحبا بالعالم! שלום עולם! Привет мир! Bonjour le monde 🙂🚀",
    "café é naïve résumé — Piña colada, Łódź, İstanbul",
    # whitespace extremes
    "  leading\n\n\ntrailing  \t \r\n  mixed   whitespace\t\tend  ",
    # literal chat specials must survive as single special tokens
    "<s><|system|>\nYou are Soren.<|eot|>\n<|user|>\nCompute 17 * 6<|eot|>\n<|assistant|>\n102<|tool_call|><|tool_result|></s>",
    '{"tool_call": {"name": "calc", "arguments": {"expr": "17*6"}}, "result": 102}',
)


def _allowed_roots() -> tuple[Path, ...]:
    repository_root = Path(__file__).resolve().parents[2]
    return (repository_root, Path(tempfile.gettempdir()).resolve())


def _require_local(path: Path) -> Path:
    resolved = path.resolve()
    if any(resolved == root or root in resolved.parents for root in _allowed_roots()):
        return resolved
    raise ValueError(
        "corpus must be repo-local (inside this repository or the system "
        f"temp directory for pipeline proofs); refusing external path: {path}"
    )


def collect_corpus_files(corpus: Path) -> list[Path]:
    """Collect ``.txt``/``.md``/``.py`` corpus files from a file or directory.

    Refuses an empty corpus (no matching files, or only whitespace text is
    checked by the caller) and any path outside the repository / temp dirs.
    """
    corpus = Path(corpus)
    if not corpus.exists():
        raise FileNotFoundError(f"Tokenizer corpus does not exist: {corpus}")
    resolved = _require_local(corpus)
    if resolved.is_file():
        if resolved.suffix.lower() not in CORPUS_SUFFIXES:
            raise ValueError(
                f"corpus file must be .txt, .md or .py, got {resolved.name!r}"
            )
        return [resolved]
    files = [
        path
        for path in sorted(resolved.rglob("*"), key=lambda p: p.as_posix())
        if path.is_file()
        and path.suffix.lower() in CORPUS_SUFFIXES
        and ".git" not in path.relative_to(resolved).parts
        and "__pycache__" not in path.relative_to(resolved).parts
    ]
    if not files:
        raise ValueError(
            f"Tokenizer corpus is empty: no .txt/.md/.py files under {corpus}"
        )
    return files


def build_corpus_text(files: Iterable[Path]) -> tuple[str, str]:
    """Concatenate corpus files; return ``(text, sha256_of_utf8_bytes)``."""
    chunks: list[str] = []
    for path in files:
        try:
            chunks.append(Path(path).read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError(f"corpus file is not valid UTF-8: {path}: {exc}") from exc
    text = "\n".join(chunks)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, digest


def default_soren_tokenizer_version(actual_vocab_size: int, corpus_sha256: str) -> str:
    """Version name from the *actual* vocab so names never overstate size."""
    return (
        f"soren-bpe-{actual_vocab_size}-tok{tokenizers_version}-"
        f"{corpus_sha256[:12]}"
    )


def verify_soren_tokenizer(
    tokenizer: Tokenizer,
    samples: Iterable[str] = SOREN_VALIDATION_SAMPLES,
) -> dict[str, Any]:
    """Round-trip + special-token verification for a Soren tokenizer."""
    failures: list[dict[str, Any]] = []
    special_token_ids = {
        token: tokenizer.token_to_id(token) for token in SOREN_SPECIAL_TOKENS
    }
    if special_token_ids != EXPECTED_SPECIAL_TOKEN_IDS:
        failures.append(
            {
                "sample_index": None,
                "reason": "special_token_ids_not_stable_schema_ids",
                "expected": dict(EXPECTED_SPECIAL_TOKEN_IDS),
                "actual": special_token_ids,
            }
        )
    vocabulary_size = tokenizer.get_vocab_size()
    checked = 0
    for index, sample in enumerate(samples):
        if not isinstance(sample, str):
            failures.append({"sample_index": index, "reason": "sample_is_not_text"})
            continue
        checked += 1
        ids = tokenizer.encode(sample, add_special_tokens=False).ids
        if tokenizer.encode(sample, add_special_tokens=False).ids != ids:
            failures.append({"sample_index": index, "reason": "non_deterministic_encoding"})
            continue
        if any(token_id < 0 or token_id >= vocabulary_size for token_id in ids):
            failures.append({"sample_index": index, "reason": "token_id_out_of_range"})
            continue
        if tokenizer.decode(ids, skip_special_tokens=False) != sample:
            failures.append({"sample_index": index, "reason": "roundtrip_mismatch"})
    if checked == 0:
        failures.append({"sample_index": None, "reason": "no_text_samples"})
    return {
        "passed": not failures,
        "samples_checked": checked,
        "vocabulary_size": vocabulary_size,
        "special_token_ids": special_token_ids,
        "expected_special_token_ids": dict(EXPECTED_SPECIAL_TOKEN_IDS),
        "failures": failures,
    }


def _expected_vocab_size(config: Any) -> int:
    if isinstance(config, int) and not isinstance(config, bool):
        return config
    if isinstance(config, Mapping):
        value = config.get("vocab_size")
        if value is None and isinstance(config.get("config"), Mapping):
            value = config["config"].get("vocab_size")
        if value is not None:
            return int(value)
        raise ValueError("config mapping has no vocab_size")
    value = getattr(config, "vocab_size", None)
    if value is not None:
        return int(value)
    raise ValueError(f"config {type(config).__name__} has no vocab_size")


def check_tokenizer_matches_config(
    tokenizer_path: str | Path,
    config: Any,
) -> dict[str, Any]:
    """Detect a tokenizer/model-config ``vocab_size`` mismatch.

    ``tokenizer_path`` may be a release directory (``manifest.json`` +
    ``tokenizer.json``) or a bare tokenizer JSON file. ``config`` may be a
    Soren/Veyra config object, a mapping with ``vocab_size`` (optionally
    nested under ``config``), or a plain int.

    Returns a report dict on agreement; raises ``ValueError`` naming both
    sizes (and the tokenizer SHA-256) on mismatch, following the
    ``verify_tokenizer_checkpoint_binding`` convention in ``schema.py``.
    """
    path = Path(tokenizer_path)
    if path.is_dir():
        tokenizer_file = path / "tokenizer.json"
        if (path / "manifest.json").is_file():
            tokenizer, _manifest = load_tokenizer_release(path)
        elif tokenizer_file.is_file():
            tokenizer = Tokenizer.from_file(str(tokenizer_file))
        else:
            raise FileNotFoundError(f"Tokenizer artifact not found under: {path}")
    elif path.is_file():
        tokenizer_file = path
        tokenizer = load_tokenizer(path)
    else:
        raise FileNotFoundError(f"Tokenizer not found: {path}")

    expected = _expected_vocab_size(config)
    actual = tokenizer.get_vocab_size()
    digest = sha256_file(tokenizer_file)
    if actual != expected:
        raise ValueError(
            f"Tokenizer vocab_size mismatch: tokenizer has {actual}, "
            f"config expects {expected} (tokenizer_sha256={digest})"
        )
    return {
        "compatible": True,
        "tokenizer_path": str(tokenizer_file),
        "tokenizer_sha256": digest,
        "vocab_size": actual,
        "expected_vocab_size": expected,
    }


def train_and_publish_soren_tokenizer(
    corpus: Path,
    vocab_size: int = 32768,
    *,
    release_root: Path,
    release_version: str | None = None,
) -> dict[str, Any]:
    """Train on ``corpus`` (file or dir), publish a release, and verify it.

    Returns a report with requested vs. actual vocab sizes, the corpus
    SHA-256, round-trip verification, special-token IDs, the release path
    and the tokenizer SHA-256. ``vocab_size_warning`` is non-None when the
    corpus could not support the requested vocabulary size.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    files = collect_corpus_files(Path(corpus))
    text, corpus_sha256 = build_corpus_text(files)
    if not text.strip():
        raise ValueError("Tokenizer corpus is empty: no text content found")
    if len(text) < 200:
        raise ValueError(
            f"Tokenizer corpus is too short ({len(text)} chars, need >= 200); "
            "provide a real licensed corpus (synthetic fallback is disabled here)"
        )

    repository_root = Path(__file__).resolve().parents[2]
    corpus_labels: list[str] = []
    for path in files:
        try:
            corpus_labels.append(path.resolve().relative_to(repository_root).as_posix())
        except ValueError:
            corpus_labels.append(path.name)

    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".txt", prefix="soren-corpus-",
        delete=False,
    ) as handle:
        handle.write(text)
        combined_path = Path(handle.name)
    try:
        tokenizer = train_tokenizer(
            combined_path,
            vocab_size,
            special_tokens=SOREN_SPECIAL_TOKENS,
        )
    finally:
        combined_path.unlink(missing_ok=True)

    actual_vocab_size = tokenizer.get_vocab_size()
    verification = verify_soren_tokenizer(tokenizer)
    if not verification["passed"]:
        reasons = sorted({item["reason"] for item in verification["failures"]})
        raise ValueError(f"Soren tokenizer verification failed: {', '.join(reasons)}")

    warning = None
    if actual_vocab_size < vocab_size:
        warning = (
            f"requested vocab size {vocab_size} is not achievable on this "
            f"corpus; actual vocab size is {actual_vocab_size} "
            "(corpus too small for the requested vocabulary)"
        )
    version = release_version or default_soren_tokenizer_version(
        actual_vocab_size, corpus_sha256
    )
    release = publish_tokenizer_release(
        tokenizer,
        Path(release_root),
        version,
        training_config={
            "corpus_sha256": corpus_sha256,
            "corpus_files": corpus_labels,
            "corpus_file_count": len(files),
            "corpus_chars": len(text),
            "requested_vocab_size": vocab_size,
            "actual_vocab_size": actual_vocab_size,
            "vocab_size": actual_vocab_size,
            "vocab_size_warning": warning,
            "minimum_frequency": 2,
            "initial_alphabet": "sorted ByteLevel alphabet",
            "special_tokens": list(SOREN_SPECIAL_TOKENS),
            "pipeline": "soren-tokenizer-wp41",
            "production_tokenizer": False,
        },
        validation_samples=(*SOREN_VALIDATION_SAMPLES, text[:4096]),
    )

    loaded, manifest = load_tokenizer_release(release)
    reloaded_verification = verify_soren_tokenizer(loaded)
    if not reloaded_verification["passed"]:
        raise RuntimeError("reloaded Soren tokenizer failed verification")
    return {
        "release_path": release,
        "tokenizer_path": release / "tokenizer.json",
        "release_version": version,
        "manifest": manifest,
        "tokenizer_sha256": manifest["sha256"],
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": actual_vocab_size,
        "vocab_size_warning": warning,
        "corpus_sha256": corpus_sha256,
        "corpus_files": corpus_labels,
        "corpus_file_count": len(files),
        "corpus_chars": len(text),
        "verification": reloaded_verification,
        "special_token_ids": reloaded_verification["special_token_ids"],
    }
