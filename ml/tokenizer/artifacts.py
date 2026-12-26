"""Versioned tokenizer artifact validation and manifests."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

from tokenizers import Tokenizer, __version__ as tokenizers_version


SPECIAL_TOKENS = ("</s>", "<pad>", "<unk>")
# All ten chat specials in ``ml/tokenizer/schema.py`` order (stable IDs 0..9).
# Legacy releases carry only SPECIAL_TOKENS; Soren releases carry all ten.
# Validation/manifests include a chat special only when the tokenizer has it,
# so legacy artifacts stay byte-compatible and newly trained Soren artifacts
# record every special-token ID.
SOREN_SPECIAL_TOKENS = SPECIAL_TOKENS + (
    "<s>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|eot|>",
)
_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}\Z")
DEFAULT_VALIDATION_SAMPLES = (
    "",
    "ordinary English text",
    " leading and trailing spaces ",
    "several   consecutive spaces",
    "tabs\tand\r\nnewlines\n",
    "punctuation !?.,;:—()[]{}",
    "numbers 0123456789",
    "https://example.test/path?q=Veyra%20Prime",
    "def greet(name):\n\treturn f'Hello, {name}!'\n",
    "café e\u0301 Καλημέρα 世界 مرحبا שלום 🙂",
    "literal special spellings: </s><pad><unk>",
    "Long input. " * 512,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_tokenizer_version(vocabulary_size: int, corpus_sha256: str) -> str:
    if vocabulary_size <= 0 or not re.fullmatch(r"[a-f0-9]{64}", corpus_sha256):
        raise ValueError("A positive vocabulary size and lowercase SHA-256 are required")
    return (
        f"veyra-bpe-{vocabulary_size}-tok{tokenizers_version}-"
        f"{corpus_sha256[:12]}"
    )


def validate_tokenizer_roundtrip(
    tokenizer: Tokenizer,
    samples: Iterable[str],
) -> dict[str, Any]:
    checked = 0
    failures: list[dict[str, Any]] = []
    vocabulary_size = tokenizer.get_vocab_size()

    special_token_ids: dict[str, int | None] = {
        token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS
    }
    # Record any additional Soren chat specials the tokenizer carries, so a
    # Soren manifest pins all ten IDs while a legacy (3-special) manifest is
    # unchanged.
    for token in SOREN_SPECIAL_TOKENS[len(SPECIAL_TOKENS):]:
        extra_id = tokenizer.token_to_id(token)
        if extra_id is not None:
            special_token_ids[token] = extra_id
    recorded_ids = list(special_token_ids.values())
    if (
        any(token_id is None for token_id in recorded_ids)
        or len(set(recorded_ids)) != len(recorded_ids)
    ):
        failures.append({"sample_index": None, "reason": "invalid_special_token_ids"})

    for sample_index, text in enumerate(samples):
        if not isinstance(text, str):
            failures.append({"sample_index": sample_index, "reason": "sample_is_not_text"})
            continue
        checked += 1
        first = tokenizer.encode(text, add_special_tokens=False)
        second = tokenizer.encode(text, add_special_tokens=False)
        if first.ids != second.ids:
            failures.append({"sample_index": sample_index, "reason": "non_deterministic_encoding"})
            continue
        if any(token_id < 0 or token_id >= vocabulary_size for token_id in first.ids):
            failures.append({"sample_index": sample_index, "reason": "token_id_out_of_range"})
            continue
        if tokenizer.decode(first.ids, skip_special_tokens=False) != text:
            failures.append({"sample_index": sample_index, "reason": "roundtrip_mismatch"})

    if checked == 0:
        failures.append({"sample_index": None, "reason": "no_text_samples"})

    return {
        "passed": not failures,
        "samples_checked": checked,
        "vocabulary_size": vocabulary_size,
        "special_token_ids": special_token_ids,
        "failures": failures,
    }


def _manifest_for(
    tokenizer_path: Path,
    version: str,
    training_config: dict[str, Any],
    validation: dict[str, Any],
) -> dict[str, Any]:
    tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    return {
        "schema_version": 1,
        "tokenizer_version": version,
        "artifact": tokenizer_path.name,
        "sha256": sha256_file(tokenizer_path),
        "vocabulary_size": validation["vocabulary_size"],
        "algorithm": tokenizer_data.get("model", {}).get("type", "unknown"),
        "special_token_ids": validation["special_token_ids"],
        "normalizer": tokenizer_data.get("normalizer"),
        "pre_tokenizer": tokenizer_data.get("pre_tokenizer"),
        "decoder": tokenizer_data.get("decoder"),
        "post_processor": tokenizer_data.get("post_processor"),
        "library": {"name": "tokenizers", "version": tokenizers_version},
        "training_config": training_config,
        "validation": validation,
        "compatibility": {
            "status": "tokenizer_only",
            "checkpoint_fingerprint": None,
            "model_config_fingerprint": None,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def publish_tokenizer_release(
    tokenizer: Tokenizer,
    release_root: Path,
    version: str,
    *,
    training_config: dict[str, Any],
    validation_samples: Iterable[str],
) -> Path:
    if not _VERSION_PATTERN.fullmatch(version) or version in {".", ".."}:
        raise ValueError("version must be a simple artifact identifier")

    validation = validate_tokenizer_roundtrip(tokenizer, validation_samples)
    if not validation["passed"]:
        reasons = sorted({item["reason"] for item in validation["failures"]})
        raise ValueError(f"Tokenizer validation failed: {', '.join(reasons)}")

    root = release_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / version
    if destination.exists():
        raise FileExistsError(f"Tokenizer release already exists: {version}")

    with tempfile.TemporaryDirectory(prefix=f".{version}-", dir=root) as staging_name:
        staging = Path(staging_name)
        tokenizer_path = staging / "tokenizer.json"
        tokenizer.save(str(tokenizer_path))
        manifest = _manifest_for(tokenizer_path, version, training_config, validation)
        manifest_path = staging / "manifest.json"
        with manifest_path.open("x", encoding="utf-8") as output:
            json.dump(manifest, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        try:
            os.rename(staging, destination)
        except FileExistsError as exc:
            raise FileExistsError(f"Tokenizer release already exists: {version}") from exc

    return destination


def load_tokenizer_release(
    release_path: Path,
    *,
    expected_fingerprint: str | None = None,
) -> tuple[Tokenizer, dict[str, Any]]:
    manifest_path = release_path / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError("Tokenizer release manifest is missing") from exc
    except json.JSONDecodeError as exc:
        raise ValueError("Tokenizer release manifest is invalid JSON") from exc

    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported tokenizer release manifest")
    if manifest.get("tokenizer_version") != release_path.name:
        raise ValueError("Tokenizer release directory and manifest version do not match")
    if manifest.get("artifact") != "tokenizer.json":
        raise ValueError("Tokenizer release artifact path is invalid")
    validation = manifest.get("validation")
    if not isinstance(validation, dict) or validation.get("passed") is not True:
        raise ValueError("Tokenizer release has no passing round-trip validation")

    artifact_path = release_path / "tokenizer.json"
    if not artifact_path.is_file():
        raise ValueError("Tokenizer release artifact is missing")
    fingerprint = manifest.get("sha256")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[a-f0-9]{64}", fingerprint):
        raise ValueError("Tokenizer release fingerprint is invalid")
    if sha256_file(artifact_path) != fingerprint:
        raise ValueError("Tokenizer release artifact fingerprint does not match")
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ValueError("Tokenizer fingerprint does not match the checkpoint")

    tokenizer = Tokenizer.from_file(str(artifact_path))
    if tokenizer.get_vocab_size() != manifest.get("vocabulary_size"):
        raise ValueError("Tokenizer vocabulary does not match the release manifest")
    manifest_special_ids = manifest.get("special_token_ids")
    if not isinstance(manifest_special_ids, dict) or any(
        token not in manifest_special_ids for token in SPECIAL_TOKENS
    ):
        raise ValueError("Tokenizer special-token IDs do not match the release manifest")
    # Verify every ID the manifest pins: the legacy trio for old releases,
    # all ten chat specials for Soren releases.
    for token, expected_id in manifest_special_ids.items():
        if tokenizer.token_to_id(str(token)) != expected_id:
            raise ValueError("Tokenizer special-token IDs do not match the release manifest")
    return tokenizer, manifest
