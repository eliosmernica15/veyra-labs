#!/usr/bin/env python3
"""Tests for Soren release packaging and artifact verification (WP15)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
import torch

from ml.models.loader import load_any_checkpoint, save_safetensors_checkpoint
from ml.models.veyra007_008 import Veyra007Config, Veyra007ForCausalLM
from ml.training.checkpoint_hub import compute_manifest, write_completed_marker
from scripts.package_soren_release import PackagingError, main as package_main, package_release
from scripts.verify_soren_artifacts import main as verify_main
from scripts.verify_soren_artifacts import verify_release

VOCAB_SIZE = 32
MODEL_ID = "soren-tiny-v0.1"

_SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def _tiny_config() -> Veyra007Config:
    """Tiny Veyra-007 config so the whole packaging test stays fast."""
    return Veyra007Config(
        architecture_version="veyra-007",
        vocab_size=VOCAB_SIZE,
        context_length=8,
        embed_dim=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        intermediate_dim=32,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_num_heads=1,
        mtp_loss_weight=0.25,
        num_shared_experts=0,
        num_routed_experts=0,
        num_experts_per_tok=2,
        hybrid_linear_attention=False,
    )


def _write_checkpoint(root: Path, *, with_marker: bool) -> Veyra007Config:
    torch.manual_seed(0)
    config = _tiny_config()
    model = Veyra007ForCausalLM(config)
    save_safetensors_checkpoint(
        root,
        model,
        {
            "architecture_version": config.architecture_version,
            "config": config.to_dict(),
            "vocab_size": config.vocab_size,
        },
    )
    if with_marker:
        write_completed_marker(root, compute_manifest(root))
    return config


def _write_tokenizer(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab = {"</s>": 0, "<pad>": 1, "<unk>": 2}
    vocab.update({f"w{index}": index + 3 for index in range(VOCAB_SIZE - 3)})
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 8}) + "\n",
        encoding="utf-8",
    )
    return root


def _metadata(**overrides) -> dict:
    payload = {
        "model_id": MODEL_ID,
        "display_name": "Soren Tiny Unit-Test Model",
        "license": "Apache-2.0",
        "source_commit": "0123456789abcdef0123456789abcdef01234567",
        "training_run_id": "run-soren-wp15-unit",
        "dataset_manifest_sha256": hashlib.sha256(b"soren-wp15-dataset").hexdigest(),
        "tokenizer_id": "soren-unit-tokenizer-v1",
        "lineage": (
            "Native Veyra-007-derived Soren decoder built for a unit test; "
            "no third-party weights are involved."
        ),
        "intended_use": "Packaging pipeline unit tests only; not a production model.",
        "teacher_provenance": [],
        "training_data_summary": (
            "Synthetic unit-test data identified by the dataset manifest hash."
        ),
        "chat_template": (
            "{% for message in messages %}"
            "{{ message['role'] }}: {{ message['content'] }}\n"
            "{% endfor %}"
        ),
    }
    payload.update(overrides)
    return payload


def _evaluation_report(artifact_manifest_sha256: str) -> dict:
    return {
        "schema": "soren.evaluation_report.v1",
        "model_id": MODEL_ID,
        "artifact_manifest_sha256": artifact_manifest_sha256,
        "suites": [
            {"name": "general_knowledge", "n": 10, "score": 0.5,
             "ci95": [0.3, 0.7], "seed": 7},
            {"name": "reasoning", "n": 8, "score": 0.25,
             "ci95": [0.1, 0.4], "seed": 7},
        ],
        "safety": {"prompt_injection": 0.9, "refusal_quality": 0.85},
        "throughput": {"tokens_per_sec": 123.4, "peak_mem_mb": 42.0},
        "limitations": [
            "Randomly initialized tiny model: scores exercise the pipeline and do "
            "not measure capability."
        ],
        "raw_results_sha256": hashlib.sha256(b"soren-wp15-raw").hexdigest(),
    }


def _write_inputs(
    base: Path,
    *,
    with_marker: bool = True,
    metadata: dict | None = None,
) -> dict[str, Path]:
    base.mkdir(parents=True, exist_ok=True)
    checkpoint = base / "checkpoint"
    _write_checkpoint(checkpoint, with_marker=with_marker)
    tokenizer = _write_tokenizer(base / "tokenizer")
    license_file = base / "LICENSE"
    license_file.write_text("Apache License, Version 2.0 (unit-test fixture)\n", encoding="utf-8")

    metadata_path = base / "release.json"
    metadata_path.write_text(
        json.dumps(_metadata(**(metadata or {})), indent=2) + "\n", encoding="utf-8"
    )

    if with_marker:
        artifact_sha = json.loads(
            (checkpoint / "COMPLETED").read_text(encoding="utf-8")
        )["manifest_sha256"]
    else:
        artifact_sha = hashlib.sha256(b"unverified").hexdigest()
    evaluation = base / "eval.json"
    evaluation.write_text(
        json.dumps(_evaluation_report(artifact_sha), indent=2) + "\n", encoding="utf-8"
    )
    return {
        "checkpoint": checkpoint,
        "tokenizer": tokenizer,
        "license": license_file,
        "metadata": metadata_path,
        "evaluation": evaluation,
    }


def _package(inputs: dict[str, Path], output: Path) -> dict:
    return package_release(
        checkpoint_dir=inputs["checkpoint"],
        tokenizer_dir=inputs["tokenizer"],
        release_metadata=inputs["metadata"],
        evaluation_report=inputs["evaluation"],
        output_dir=output,
        license_file=inputs["license"],
    )


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def test_package_refuses_checkpoint_without_completed_marker(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs", with_marker=False)
    output = tmp_path / "release"

    with pytest.raises(PackagingError, match="COMPLETED"):
        _package(inputs, output)

    assert not output.exists()


def test_package_refuses_tampered_checkpoint(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    (inputs["checkpoint"] / "model.safetensors").write_bytes(b"not the weights")

    with pytest.raises(PackagingError, match="unverified"):
        _package(inputs, tmp_path / "release")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("display_name", "<Soren release name>"),
        ("license", "tbd"),
        ("dataset_manifest_sha256", "unknown"),
        ("training_run_id", ""),
    ],
)
def test_package_refuses_placeholder_metadata(
    tmp_path: Path, field: str, value: str
) -> None:
    inputs = _write_inputs(tmp_path / "inputs", metadata={field: value})

    with pytest.raises(PackagingError, match="placeholder"):
        _package(inputs, tmp_path / "release")


def test_package_refuses_non_empty_output_directory(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"
    output.mkdir()
    (output / "keep.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(PackagingError, match="non-empty"):
        _package(inputs, output)

    assert (output / "keep.txt").read_text(encoding="utf-8") == "keep me"


# ---------------------------------------------------------------------------
# Successful packaging and verification
# ---------------------------------------------------------------------------


def test_packages_tiny_checkpoint_and_verifies(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"

    result = _package(inputs, output)

    assert result["release_id"] == MODEL_ID
    assert re.fullmatch(r"[0-9a-f]{64}", result["manifest_sha256"])
    assert re.fullmatch(r"[0-9a-f]{64}", result["completed_manifest_sha256"])
    assert {path.name for path in output.iterdir()} == {
        "model.safetensors",
        "metadata.json",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "LICENSE",
        "README.md",
        "manifest.json",
        "COMPLETED",
    }

    verification = verify_release(output)
    assert verification["passed"], verification["problems"]
    assert verification["completed_marker"] is True

    marker = json.loads((output / "COMPLETED").read_text(encoding="utf-8"))
    marker_paths = {entry["path"] for entry in marker["files"]}
    assert "manifest.json" in marker_paths
    assert "COMPLETED" not in marker_paths

    _model, _meta, config = load_any_checkpoint(output)
    assert config.vocab_size == VOCAB_SIZE

    generation = json.loads((output / "generation_config.json").read_text(encoding="utf-8"))
    assert generation["eos_token_id"] == 0
    assert generation["max_new_tokens"] == 8

    card = (output / "README.md").read_text(encoding="utf-8")
    assert MODEL_ID in card
    assert "require release qualification" in card
    assert "frontier_qualified: true" not in card
    assert "state-of-the-art" not in card.lower()


def test_tampered_file_is_detected(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"
    _package(inputs, output)

    target = output / "config.json"
    data = bytearray(target.read_bytes())
    data[0] = ord("X") if data[0] != ord("X") else ord("Y")
    target.write_bytes(bytes(data))

    result = verify_release(output)

    assert not result["passed"]
    assert any(problem.startswith("sha256 mismatch: config.json")
               for problem in result["problems"])


def test_extra_file_is_detected(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"
    _package(inputs, output)
    (output / "unexpected.bin").write_bytes(b"extra")

    result = verify_release(output)

    assert not result["passed"]
    assert "unexpected file: unexpected.bin" in result["problems"]


def test_manifest_hash_mismatch_is_detected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"
    _package(inputs, output)

    result = verify_release(output, expected_manifest_sha256="1" * 64)
    assert not result["passed"]
    assert any(problem.startswith("manifest sha256 mismatch")
               for problem in result["problems"])

    assert verify_main(
        [str(output), "--expected-manifest-sha256", "1" * 64, "--json"]
    ) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "soren.artifact_verification.v1"
    assert payload["passed"] is False


def test_verify_exit_codes_for_invalid_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"
    _package(inputs, output)

    assert verify_main([str(tmp_path / "does-not-exist")]) == 2
    assert verify_main(
        [str(output), "--expected-manifest-sha256", "not-a-hash"]
    ) == 2
    assert verify_main([str(output), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True

    (output / "COMPLETED").unlink()
    assert verify_release(output)["passed"] is True
    assert verify_release(output, require_completed=True)["passed"] is False


def test_model_card_and_manifest_have_no_secret_looking_strings(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"
    _package(inputs, output)

    for name in ("README.md", "manifest.json", "metadata.json",
                 "config.json", "generation_config.json"):
        text = (output / name).read_text(encoding="utf-8")
        for pattern in _SECRET_PATTERNS:
            assert pattern.search(text) is None, f"{name} matched {pattern.pattern}"


def test_package_cli_reports_release_id_and_manifest_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _write_inputs(tmp_path / "inputs")
    output = tmp_path / "release"

    code = package_main(
        [
            "--checkpoint", str(inputs["checkpoint"]),
            "--tokenizer-dir", str(inputs["tokenizer"]),
            "--release-metadata", str(inputs["metadata"]),
            "--evaluation-report", str(inputs["evaluation"]),
            "--output", str(output),
            "--license-file", str(inputs["license"]),
        ]
    )

    assert code == 0
    printed = capsys.readouterr().out
    assert f"release_id: {MODEL_ID}" in printed
    assert re.search(r"manifest_sha256: [0-9a-f]{64}", printed)
    assert verify_release(output)["passed"]


def test_package_cli_returns_2_on_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = _write_inputs(tmp_path / "inputs", with_marker=False)

    code = package_main(
        [
            "--checkpoint", str(inputs["checkpoint"]),
            "--tokenizer-dir", str(inputs["tokenizer"]),
            "--release-metadata", str(inputs["metadata"]),
            "--evaluation-report", str(inputs["evaluation"]),
            "--output", str(tmp_path / "release"),
            "--license-file", str(inputs["license"]),
        ]
    )

    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_manifest_is_deterministic_for_identical_inputs(tmp_path: Path) -> None:
    source = tmp_path / "inputs"
    inputs = _write_inputs(source)
    clone_root = tmp_path / "inputs-clone"
    shutil.copytree(source, clone_root)
    cloned = {key: clone_root / path.relative_to(source) for key, path in inputs.items()}

    first = _package(inputs, tmp_path / "release-a")
    second = _package(cloned, tmp_path / "release-b")

    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert first["completed_manifest_sha256"] == second["completed_manifest_sha256"]
    assert (tmp_path / "release-a" / "manifest.json").read_bytes() == (
        tmp_path / "release-b" / "manifest.json"
    ).read_bytes()
    assert (tmp_path / "release-a" / "COMPLETED").read_bytes() == (
        tmp_path / "release-b" / "COMPLETED"
    ).read_bytes()
