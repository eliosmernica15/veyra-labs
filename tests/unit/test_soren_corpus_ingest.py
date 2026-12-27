#!/usr/bin/env python3
"""Tests for the licensed-corpus catalog and ingestion pipeline (WP49)."""
from __future__ import annotations

import json

import pytest

from ml.data.corpus_sources import CORPUS_SOURCES as CORPUS_CATALOG, CorpusSource
from scripts.ingest_corpus import RecordingRunner, build_shards, iter_filtered_records, main


def _source() -> CorpusSource:
    return CORPUS_CATALOG[0]


def test_catalog_all_unverified_and_pinned():
    assert CORPUS_CATALOG
    for entry in CORPUS_CATALOG:
        assert entry.license_verified is False
        assert len(entry.revision) == 40
        assert entry.license
        assert "/" in entry.hf_dataset_id


def test_catalog_refuses_verified_true():
    src = _source()
    with pytest.raises(Exception):
        CorpusSource(key=src.key, hf_dataset_id=src.hf_dataset_id, revision=src.revision,
                     license=src.license, domain=src.domain, license_verified=True)


def test_iter_filtered_dedup_withdrawal_and_budget(tmp_path):
    src = _source()
    long = "word " * 100
    records = [
        {"text": long},
        {"text": long},  # duplicate
        {"text": "short"},
        {"text": "other " * 100},
    ]

    class FakeLedger:
        def is_withdrawn(self, digest: str) -> bool:
            from scripts.ingest_corpus import _document_hash

            return digest == _document_hash("other " * 100)

    texts, stats = iter_filtered_records(src, records, ledger=FakeLedger(), max_bytes=10**9)  # type: ignore[arg-type]
    assert stats["kept"] == 1 and stats["duplicate"] == 1 and stats["short"] == 1 and stats["withdrawn"] == 1
    assert texts == [long]

    texts, stats = iter_filtered_records(src, records, ledger=None, max_bytes=10)
    assert stats["bytes"] <= 10


def test_build_shards(tmp_path):
    src = _source()
    shards = build_shards(src, ["a " * 100, "b " * 100], tmp_path, shard_bytes=300)
    assert shards and all(p.read_text(encoding="utf-8") for p in shards)


def test_ingest_refuses_unverified_without_review(capsys):
    assert main(["--source", _source().key]) == 2
    err = capsys.readouterr().err
    assert "license-unverified" in err


def test_ingest_dry_run_executes_nothing(tmp_path):
    runner = RecordingRunner()
    rc = main(["--source", _source().key, "--out-dir", str(tmp_path / "out"),
               "--i-confirm-review", "review-2026-12-27-test"], runner=runner)
    assert rc == 0
    assert runner.calls == []


def test_ingest_execute_uploads_with_recording_runner(tmp_path):
    src = _source()
    manifest = {"schema": "soren.dataset_manifest.v1", "dataset_id": src.key}
    from scripts.ingest_corpus import upload_shards

    shard = tmp_path / "shard-0000.txt"
    shard.write_text("hello " * 50, encoding="utf-8")
    runner = RecordingRunner()
    commands = upload_shards([shard], src, manifest, tmp_path, runner=runner, execute=True)
    assert runner.calls == commands
    assert all(cmd[:2] == ["hf", "upload"] for cmd in commands)
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["dataset_id"] == src.key


def test_ingest_refuses_oversized_upload(tmp_path):
    src = _source()
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * (10_000_001))
    from scripts.ingest_corpus import upload_shards

    with pytest.raises(ValueError, match="oversized"):
        upload_shards([big], src, {}, tmp_path, runner=RecordingRunner(), execute=False)

