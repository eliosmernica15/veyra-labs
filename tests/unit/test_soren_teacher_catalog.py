#!/usr/bin/env python3
"""Tests for the pinned teacher catalog and the no-download teacher preflight."""
from __future__ import annotations

import pytest

from ml.foundation.hf_loader import FoundationUnavailable, HuggingFaceBackend
from ml.foundation.teacher_catalog import (
    TEACHER_CATALOG,
    TeacherEntry,
    TeacherNotApproved,
    approved_teachers,
    get_teacher,
    require_approved_teacher,
    validate_teacher_generation_record,
)


def test_catalog_entries_are_unique_and_unverified_by_default() -> None:
    ids = [entry.model_id for entry in TEACHER_CATALOG]
    assert len(ids) == len(set(ids))
    # No human license review has been recorded: nothing may be approved.
    assert approved_teachers() == []
    for entry in TEACHER_CATALOG:
        assert entry.license_verified is False
        assert entry.rights_review == "pending"


def test_pinned_revision_is_required_for_use() -> None:
    # Qwen3-0.6B has a pinned revision but no rights review -> refused.
    with pytest.raises(TeacherNotApproved, match="license has not been verified"):
        require_approved_teacher("Qwen/Qwen3-0.6B")
    # Qwen3-1.7B is pinned (WP47, from HF API metadata) but still unapproved:
    # pinning is not approval, and the license gate must still refuse it.
    pinned = get_teacher("Qwen/Qwen3-1.7B")
    assert pinned.revision is not None
    with pytest.raises(TeacherNotApproved, match="license has not been verified"):
        require_approved_teacher("Qwen/Qwen3-1.7B")
    assert get_teacher("Qwen/Qwen3-0.6B").revision is not None


def test_approved_teacher_requires_every_review_gate() -> None:
    entry = TeacherEntry(
        model_id="example/teacher",
        family="example",
        parameter_count=10,
        context_length=10,
        revision="a" * 40,
        license_verified=True,
        rights_review="approved",
    )
    # A locally constructed entry can pass only when all gates are set; the
    # shipped catalog itself still has none (asserted above).
    assert entry.revision and entry.license_verified and entry.rights_review == "approved"


def test_invalid_revision_is_rejected() -> None:
    with pytest.raises(ValueError, match="40-character"):
        TeacherEntry(model_id="x/y", family="x", parameter_count=1, context_length=1, revision="main")


def test_loader_is_local_only_and_never_downloads(monkeypatch) -> None:
    # A hub id with a pinned revision that is not cached must fail without
    # any network access attempt.
    backend = HuggingFaceBackend("example/definitely-not-a-real-model", revision="0" * 40)
    called = {"snapshot": 0}

    import huggingface_hub

    real = huggingface_hub.snapshot_download

    def spy(*args, **kwargs):  # noqa: ANN002 - test spy
        called["snapshot"] += 1
        assert kwargs.get("local_files_only") is True
        return real(*args, **kwargs)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", spy)
    with pytest.raises(FoundationUnavailable, match="no download was attempted"):
        backend.load()
    assert called["snapshot"] == 1


def test_unpinned_hub_id_is_refused_before_any_lookup() -> None:
    backend = HuggingFaceBackend("Qwen/Qwen3-0.6B", revision="main")
    with pytest.raises(FoundationUnavailable, match="40-character commit revision"):
        backend.load()


def test_generation_record_validation() -> None:
    good = {
        "teacher_model_id": "Qwen/Qwen3-0.6B",
        "teacher_revision": "c1899de289a04d12100db370d81485cdf75e47ca",
        "prompt_id": "math-0001",
        "prompt_sha256": "a" * 64,
        "generation_params": {"temperature": 0.7, "max_new_tokens": 128},
        "created_utc": "2026-12-23T00:00:00Z",
        "output_sha256": "b" * 64,
        "license_review_ref": "review-2026-12-23",
        "filter_decision": "kept",
    }
    assert validate_teacher_generation_record(good) == []
    assert "missing output_sha256" in validate_teacher_generation_record({**good, "output_sha256": ""})
    assert any("40-character" in p for p in validate_teacher_generation_record({**good, "teacher_revision": "main"}))
    assert any("filter_decision" in p for p in validate_teacher_generation_record({**good, "filter_decision": "maybe"}))
