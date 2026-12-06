import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ml.tokenizer.artifacts import (
    default_tokenizer_version,
    load_tokenizer_release,
    publish_tokenizer_release,
    validate_tokenizer_roundtrip,
)
from ml.tokenizer.train_tokenizer import save_tokenizer, train_tokenizer
from ml.data.prepare import prepare_dataset
from ml.data.serialization import load_dataset


def _tokenizer(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Veyra Prime tokenizer manifest and exact round trip.\n"
        "def greet(name): return f'Hello, {name}!'\n"
        "café Καλημέρα 世界 مرحبا שלום 🙂\n" * 20,
        encoding="utf-8",
    )
    return train_tokenizer(corpus, vocab_size=512)


def test_release_manifest_fingerprints_and_preserves_validated_artifact(tmp_path):
    tokenizer = _tokenizer(tmp_path)
    samples = ["", " leading spaces ", "line\tbreak\n", "مرحبا 世界 🙂", "</s><pad><unk>"]

    release = publish_tokenizer_release(
        tokenizer,
        tmp_path / "artifacts" / "tokenizers",
        "veyra-tokenizer-1",
        training_config={"corpus_sha256": "a" * 64, "vocab_size": 512},
        validation_samples=samples,
    )

    artifact = release / "tokenizer.json"
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    loaded, loaded_manifest = load_tokenizer_release(
        release,
        expected_fingerprint=manifest["sha256"],
    )
    assert manifest["tokenizer_version"] == "veyra-tokenizer-1"
    assert manifest["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert manifest["vocabulary_size"] == loaded.get_vocab_size()
    assert manifest["validation"]["passed"] is True
    assert manifest["compatibility"]["status"] == "tokenizer_only"
    assert loaded_manifest == manifest
    assert validate_tokenizer_roundtrip(loaded, samples)["passed"] is True
    with pytest.raises(ValueError, match="does not match the checkpoint"):
        load_tokenizer_release(release, expected_fingerprint="0" * 64)
    artifact.write_bytes(artifact.read_bytes() + b" ")
    with pytest.raises(ValueError, match="fingerprint does not match"):
        load_tokenizer_release(release)
    with pytest.raises(FileExistsError, match="already exists"):
        publish_tokenizer_release(
            tokenizer,
            release.parent,
            "veyra-tokenizer-1",
            training_config={},
            validation_samples=samples,
        )


def test_release_rejects_unsafe_version_and_failed_roundtrip(tmp_path, monkeypatch):
    tokenizer = _tokenizer(tmp_path)
    release_root = tmp_path / "artifacts"

    with pytest.raises(ValueError, match="simple artifact identifier"):
        publish_tokenizer_release(
            tokenizer,
            release_root,
            "../escape",
            training_config={},
            validation_samples=["test"],
        )

    monkeypatch.setattr(
        "ml.tokenizer.artifacts.validate_tokenizer_roundtrip",
        lambda *_: {
            "passed": False,
            "failures": [{"reason": "roundtrip_mismatch"}],
        },
    )
    with pytest.raises(ValueError, match="roundtrip_mismatch"):
        publish_tokenizer_release(
            tokenizer,
            release_root,
            "veyra-tokenizer-2",
            training_config={},
            validation_samples=["test"],
        )
    assert not (release_root / "veyra-tokenizer-2").exists()


def test_tokenizer_training_cli_publishes_versioned_release(tmp_path):
    corpus = tmp_path / "source corpus.txt"
    corpus.write_text("Tokenization release workflow. café 世界\n" * 20, encoding="utf-8")
    release_root = tmp_path / "artifacts" / "tokenizers"
    repository_root = Path(__file__).parents[2]
    source_sha256 = hashlib.sha256(corpus.read_bytes()).hexdigest()
    release_version = default_tokenizer_version(512, source_sha256)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.tokenizer.train_tokenizer",
            "--raw",
            str(corpus),
            "--vocab-size",
            "512",
            "--release-root",
            str(release_root),
        ],
        cwd=repository_root,
        capture_output=True,
        check=True,
        text=True,
    )

    manifest_path = release_root / release_version / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "Tokenizer-only release saved to" in completed.stdout
    assert manifest["training_config"]["corpus_name"] == corpus.name
    assert manifest["training_config"]["corpus_sha256"] == source_sha256


def test_tokenizer_artifact_generation_is_reproducible(tmp_path):
    corpus = tmp_path / "reproducible.txt"
    corpus.write_text("Repeatable ByteLevel BPE training. café 世界\n" * 20, encoding="utf-8")
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"

    save_tokenizer(train_tokenizer(corpus, vocab_size=512), first)
    save_tokenizer(train_tokenizer(corpus, vocab_size=512), second)

    assert first.read_bytes() == second.read_bytes()


def test_prepared_datasets_pin_tokenizer_release_manifest(tmp_path):
    tokenizer = _tokenizer(tmp_path)
    release = publish_tokenizer_release(
        tokenizer,
        tmp_path / "releases",
        "veyra-tokenizer-dataset",
        training_config={"vocab_size": tokenizer.get_vocab_size()},
        validation_samples=["exact round trip"],
    )
    tokenizer_path = release / "tokenizer.json"
    raw_path = tmp_path / "corpus.txt"
    raw_path.write_text("Tokenized dataset provenance. " * 400, encoding="utf-8")
    train_path = tmp_path / "train.pt"
    val_path = tmp_path / "val.pt"

    prepare_dataset(raw_path, tokenizer_path, train_path, val_path, smoke_test=True)

    dataset = load_dataset(train_path)
    manifest_path = release / "manifest.json"
    assert dataset["tokenizer_sha256"] == hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    assert dataset["tokenizer_manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert dataset["tokenizer_release_version"] == "veyra-tokenizer-dataset"
    assert load_dataset(val_path)["tokenizer_sha256"] == dataset["tokenizer_sha256"]


def test_tokenizer_script_entrypoint_remains_available():
    repository_root = Path(__file__).parents[2]
    script = repository_root / "ml" / "tokenizer" / "train_tokenizer.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=repository_root,
        capture_output=True,
        check=True,
        text=True,
    )

    assert "--release-version" in completed.stdout
    assert "--output" in completed.stdout
