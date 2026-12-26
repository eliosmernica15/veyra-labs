"""WP41: Soren 32k tokenizer training pipeline (small-vocab proofs)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ml.tokenizer.artifacts import load_tokenizer_release
from ml.tokenizer.soren_tokenizer import (
    EXPECTED_SPECIAL_TOKEN_IDS,
    check_tokenizer_matches_config,
    collect_corpus_files,
    train_and_publish_soren_tokenizer,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

_CORPUS_BLOCK = (
    "The quick brown fox jumps over the lazy dog near the river bank. "
    "Machine learning models learn patterns from data using mathematical "
    "optimization and careful evaluation of every hypothesis.\n"
    "def greet(name: str) -> str:\n"
    "\treturn f'Hello, {name}!'\n"
    "Mathematics: sum_{i=1}^{n} i = n*(n+1)/2; integral of e^{-x^2} is "
    "approximately 0.8862269254527579 for x from 0 to infinity.\n"
    "Multilingual: cafe\u0301 Καλημέρα κόσμε! こんにちは世界！ "
    "مرحبا بالعالم! שלום עולם! Привет мир! 🙂🚀\n"
    "Whitespace:\t tabs,  double  spaces\r\n and newlines\n\n"
    "Numbers 0123456789 and dates 2026-12-26 stay exact.\n"
)


def _write_corpus(tmp_path: Path, repeats: int = 30) -> Path:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(_CORPUS_BLOCK * repeats, encoding="utf-8")
    return corpus


def _run_cli(corpus: Path, vocab_size: int, release_root: Path, *extra: str):
    return subprocess.run(
        [
            sys.executable,
            str(REPOSITORY_ROOT / "scripts" / "train_soren_tokenizer.py"),
            "--corpus",
            str(corpus),
            "--vocab-size",
            str(vocab_size),
            "--release-root",
            str(release_root),
            *extra,
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def test_cli_trains_small_tokenizer_roundtrip_specials_and_manifest(tmp_path):
    corpus = _write_corpus(tmp_path)
    release_root = tmp_path / "releases"

    completed = _run_cli(corpus, 512, release_root, "--release-version", "soren-test-512")

    assert completed.returncode == 0, completed.stderr
    release = release_root / "soren-test-512"
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    artifact = release / "tokenizer.json"

    # Manifest SHA-256 verifies against the artifact bytes.
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert manifest["sha256"] == digest
    assert f"tokenizer_sha256: {digest}" in completed.stdout

    tokenizer, loaded_manifest = load_tokenizer_release(release, expected_fingerprint=digest)
    assert loaded_manifest == manifest
    assert manifest["training_config"]["requested_vocab_size"] == 512
    assert manifest["training_config"]["actual_vocab_size"] == tokenizer.get_vocab_size()
    assert manifest["vocabulary_size"] == tokenizer.get_vocab_size()
    assert manifest["validation"]["passed"] is True

    # All ten chat specials present at the stable schema IDs 0..9, in the manifest.
    assert manifest["special_token_ids"] == EXPECTED_SPECIAL_TOKEN_IDS
    for token, expected_id in EXPECTED_SPECIAL_TOKEN_IDS.items():
        assert tokenizer.token_to_id(token) == expected_id

    # Lossless round-trip: whitespace/newlines, code, math, multilingual, specials.
    samples = [
        "",
        " leading and trailing spaces ",
        "several   consecutive\tspaces\r\nnewlines\n\n",
        "def greet(name):\n\treturn f'Hello, {name}!'\n",
        "∑_{i=1}^{n} i = n*(n+1)/2; ∫_0^∞ e^{-x^2} dx = √π/2 ≈ 0.8862269254527579",
        "café é Καλημέρα 世界 مرحبا שלום 🙂🚀 Привет мир",
        "<s><|system|>\nYou are Soren.<|eot|>\n<|user|>\nCompute 17 * 6<|eot|>\n<|assistant|>\n102<|eot|></s>",
        "literal </s><pad><unk><s><|tool_call|><|tool_result|>",
        "numbers 0123456789; date 2026-12-26",
    ]
    for sample in samples:
        ids = tokenizer.encode(sample, add_special_tokens=False).ids
        assert tokenizer.decode(ids, skip_special_tokens=False) == sample


def test_check_tokenizer_matches_config_detects_mismatch(tmp_path):
    corpus = _write_corpus(tmp_path, repeats=10)
    report = train_and_publish_soren_tokenizer(
        corpus, 512, release_root=tmp_path / "releases", release_version="soren-cfg-check"
    )
    tokenizer_path = report["tokenizer_path"]
    actual = report["actual_vocab_size"]
    assert actual < 32768  # a 512-request proof can never match the 32k config

    # Matching configs (object, mapping, nested mapping, int) agree.
    for config in (
        SimpleNamespace(vocab_size=actual),
        {"vocab_size": actual},
        {"config": {"vocab_size": actual}},
        actual,
    ):
        result = check_tokenizer_matches_config(tokenizer_path, config)
        assert result["compatible"] is True
        assert result["vocab_size"] == actual
        assert result["tokenizer_sha256"] == report["tokenizer_sha256"]
    # A release directory is accepted too.
    assert check_tokenizer_matches_config(report["release_path"], {"vocab_size": actual})["compatible"]

    # The real Soren-125M config (vocab_size=32768) must be DETECTED as a mismatch.
    from ml.models.soren import soren_125m_config

    with pytest.raises(ValueError, match="vocab_size mismatch"):
        check_tokenizer_matches_config(tokenizer_path, soren_125m_config())
    with pytest.raises(ValueError, match="vocab_size mismatch"):
        check_tokenizer_matches_config(tokenizer_path, {"vocab_size": 32768})


def test_corpus_too_small_honesty_reports_actual_vocab(tmp_path):
    # Limited, repetitive text: a 4096 request cannot be achieved.
    corpus = tmp_path / "tiny.txt"
    corpus.write_text("alpha beta gamma delta epsilon zeta eta theta.\n" * 30, encoding="utf-8")
    release_root = tmp_path / "releases"

    completed = _run_cli(corpus, 4096, release_root)

    assert completed.returncode == 0, completed.stderr  # no crash
    requested_match = re.search(r"Requested vocab size: (\d+)", completed.stdout)
    actual_match = re.search(r"Actual vocab size: (\d+)", completed.stdout)
    assert requested_match and actual_match
    assert int(requested_match.group(1)) == 4096
    actual = int(actual_match.group(1))
    assert actual < 4096
    assert "WARNING" in completed.stdout
    assert "not achievable" in completed.stdout

    manifest = json.loads(
        next(release_root.glob("*/manifest.json")).read_text(encoding="utf-8")
    )
    assert manifest["vocabulary_size"] == actual
    assert manifest["training_config"]["requested_vocab_size"] == 4096
    assert manifest["training_config"]["actual_vocab_size"] == actual
    assert manifest["training_config"]["vocab_size_warning"]


def test_empty_corpus_is_refused(tmp_path):
    empty_dir = tmp_path / "empty-corpus"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="empty"):
        collect_corpus_files(empty_dir)

    blank = tmp_path / "blank.txt"
    blank.write_text("  \n\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        train_and_publish_soren_tokenizer(blank, 512, release_root=tmp_path / "releases")

    completed = _run_cli(empty_dir, 512, tmp_path / "releases2")
    assert completed.returncode != 0
    assert "empty" in completed.stderr
