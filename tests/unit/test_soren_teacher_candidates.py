#!/usr/bin/env python3
"""Tests for large-teacher catalog entries and the remote specialist backend (WP47)."""
from __future__ import annotations

import pytest

from ml.foundation.deepseek_encoding_notes import (
    BOS_TOKEN,
    EOS_TOKEN,
    PINNED_REVISION,
    REFERENCE_CODE_EXECUTED,
    REMOTE_CODE_ALLOWED,
    REQUIRES_OWNER_REVIEW,
)
from ml.foundation.teacher_catalog import TEACHER_CATALOG, get_teacher
from ml.serving.remote_specialist import RemoteSpecialistBackend


def test_deepseek_entry_pinned_unverified_and_remote_only():
    entry = get_teacher("deepseek-ai/DeepSeek-V4.1-Flash-1214")
    assert entry.revision == "1589ebaad349c28fa53ee02584ff0b48c1728522"
    assert entry.license_verified is False
    assert entry.rights_review == "pending"
    limits = " ".join(entry.known_limitations).lower()
    assert "510" in limits or "763" in limits or "remote" in limits


def test_catalog_never_claims_verified_without_review():
    for entry in TEACHER_CATALOG:
        if entry.license_verified:
            assert entry.rights_review == "approved"


def test_remote_specialist_refuses_without_endpoint(monkeypatch):
    for var in ("SOREN_SPECIALIST_BASE_URL", "SOREN_SPECIALIST_API_KEY", "SOREN_SPECIALIST_MODEL"):
        monkeypatch.delenv(var, raising=False)
    backend = RemoteSpecialistBackend("deepseek-ai/DeepSeek-V4.1-Flash-1214", revision=PINNED_REVISION)
    with pytest.raises(Exception) as excinfo:
        backend.load()
    message = str(excinfo.value)
    assert "SOREN_SPECIALIST_BASE_URL" in message


def test_remote_specialist_metadata_provenance(monkeypatch):
    monkeypatch.setenv("SOREN_SPECIALIST_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("SOREN_SPECIALIST_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
    monkeypatch.setenv("SOREN_SPECIALIST_API_KEY", "test-key-value")
    backend = RemoteSpecialistBackend("deepseek-ai/DeepSeek-V4.1-Flash-1214", revision=PINNED_REVISION)
    metadata = backend.metadata
    assert metadata.is_local is False
    assert "test-key-value" not in str(metadata.to_openai_dict()) if hasattr(metadata, "to_openai_dict") else "test-key-value" not in repr(metadata)
    assert metadata.model_id == "deepseek-ai/DeepSeek-V4.1-Flash-1214"


def test_no_trust_remote_code_in_new_modules():
    from pathlib import Path

    for rel in ("ml/serving/remote_specialist.py", "ml/foundation/deepseek_encoding_notes.py",
                "ml/foundation/teacher_catalog.py"):
        text = Path(rel).read_text(encoding="utf-8")
        assert "trust_remote_code=True" not in text, rel
        assert "trust_remote_code = True" not in text, rel


def test_encoding_notes_are_documentation_only():
    assert REFERENCE_CODE_EXECUTED is False
    assert REQUIRES_OWNER_REVIEW is True
    assert REMOTE_CODE_ALLOWED is False
    assert BOS_TOKEN.startswith("<")
    assert EOS_TOKEN.startswith("<")
    assert "begin" in BOS_TOKEN and "end" in EOS_TOKEN
