#!/usr/bin/env python3
"""Tests for the no-download Qwen3 compatibility suite (WP35)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from ml.foundation.qwen_compat import (
    QwenCompatError,
    check_context_bound,
    check_snapshot,
    provenance_problems,
    smoke_prompts,
)
from ml.foundation.teacher_catalog import get_teacher

REVISION = get_teacher("Qwen/Qwen3-0.6B").revision
MODEL_ID = "Qwen/Qwen3-0.6B"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(tmp_path: Path, *, chat_template: bool = True, special: bool = True) -> Path:
    root = tmp_path / "snapshot"
    root.mkdir(parents=True, exist_ok=True)
    save_file({"w": torch.zeros(2, 2)}, str(root / "model.safetensors"))
    (root / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}), encoding="utf-8")
    (root / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"<eos>": 0, "hello": 1}}, "added_tokens": []}), encoding="utf-8"
    )
    cfg = {"eos_token": "<eos>", "pad_token": "<pad>", "bos_token": "<s>"}
    if not special:
        cfg = {"eos_token": "<eos>"}
    if chat_template:
        cfg["chat_template"] = "{% for m in messages %}{{ m.content }}{% endfor %}"
    (root / "tokenizer_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps({"eos_token_id": 0}), encoding="utf-8")
    return root


def _hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): _sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _check(root: Path, **overrides):
    kwargs = dict(
        model_id=MODEL_ID,
        expected_revision=REVISION,
        expected_hashes=_hashes(root),
        license_review_ref="review-2026-12-24-qwen3-06b",
        available_ram_bytes=10**12,
    )
    kwargs.update(overrides)
    return check_snapshot(root, **kwargs)


def _failed_names(report) -> set[str]:
    return {c.name for c in report.checks if not c.passed}


def test_valid_snapshot_passes(tmp_path):
    report = _check(_snapshot(tmp_path))
    assert report.passed, [(c.name, c.detail) for c in report.checks if not c.passed]
    assert report.weights_bytes > 0
    assert report.to_dict()["passed"] is True


def test_wrong_revision_format_fails(tmp_path):
    report = _check(_snapshot(tmp_path), expected_revision="main")
    assert not report.passed
    assert "pinned_revision_format" in _failed_names(report)


def test_unexpected_and_missing_files_fail(tmp_path):
    root = _snapshot(tmp_path)
    hashes = _hashes(root)
    del hashes["config.json"]
    report = _check(root, expected_hashes=hashes)
    assert "exact_file_list" in _failed_names(report)

    hashes = _hashes(root)
    hashes["ghost.safetensors"] = "0" * 64
    report = _check(root, expected_hashes=hashes)
    assert "exact_file_list" in _failed_names(report)


def test_tampered_hash_and_pickle_weights_fail(tmp_path):
    root = _snapshot(tmp_path)
    hashes = _hashes(root)
    hashes["model.safetensors"] = "0" * 64
    report = _check(root, expected_hashes=hashes)
    assert "sha256_manifest" in _failed_names(report)

    root = _snapshot(tmp_path / "other")
    (root / "pytorch_model.bin").write_bytes(b"pickle weights")
    report = _check(root)
    assert "no_pickle_weights" in _failed_names(report)


def test_missing_chat_template_specials_and_license_fail(tmp_path):
    root = _snapshot(tmp_path, chat_template=False, special=False)
    report = _check(root)
    assert "chat_template_present" in _failed_names(report)
    assert "special_tokens_present" in _failed_names(report)

    report = _check(_snapshot(tmp_path / "x"), license_review_ref="")
    assert "license_review_recorded" in _failed_names(report)


def test_missing_snapshot_dir_raises(tmp_path):
    with pytest.raises(QwenCompatError, match="not found"):
        check_snapshot(tmp_path / "nope", model_id=MODEL_ID, expected_revision=REVISION,
                       expected_hashes={}, license_review_ref="r")


def test_memory_gate_and_unknown_ram_note(tmp_path):
    root = _snapshot(tmp_path)
    report = _check(root, available_ram_bytes=1)
    assert "memory_estimate" in _failed_names(report)
    report = check_snapshot(root, model_id=MODEL_ID, expected_revision=REVISION,
                            expected_hashes=_hashes(root), license_review_ref="r",
                            available_ram_bytes=None)
    # Unknown RAM is noted, not silently passed as a gate.
    assert "memory_estimate" not in {c.name for c in report.checks}
    assert any("unknown" in n for n in report.notes)


def test_smoke_prompts_deterministic_and_context_bound():
    first, second = smoke_prompts(), smoke_prompts()
    assert first == second
    assert check_context_bound(first, 32_768)
    assert not check_context_bound(first, 8)


def test_provenance_problems():
    good = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "artifact_sha256": {"model.safetensors": "a" * 64},
        "provenance": "third_party_foundation",
    }
    assert provenance_problems(good, model_id=MODEL_ID, revision=REVISION) == []
    problems = provenance_problems({"model_id": MODEL_ID}, model_id=MODEL_ID, revision=REVISION)
    assert any("revision" in p for p in problems)
    assert any("artifact" in p for p in problems)
    bad = {**good, "provenance": "native_veyra"}
    assert any("provenance" in p for p in provenance_problems(bad, model_id=MODEL_ID, revision=REVISION))
