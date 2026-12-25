#!/usr/bin/env python3
"""Soren WP34: withdrawal ledger, do-not-train denylist, filtering and CLI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ml.data.soren_dataset_manifest import build_manifest, check_withdrawals
from ml.data.withdrawal import (
    ACTIVE_STATUS,
    REQUEST_SCHEMA,
    REVOKED_STATUS,
    WithdrawalLedger,
    canonical_json_bytes,
    check_denylist,
    filter_withdrawn,
    normalized_content_sha256,
)
from scripts.withdraw_soren_data import main as cli_main

D1 = "a" * 64
D2 = "b" * 64
D3 = "c" * 64
D4 = "d" * 64
STAMP = "2026-12-24T00:00:00Z"
REVISION = "0123456789abcdef0123456789abcdef01234567"


def _kwargs(**overrides):
    params = {
        "source_id": "corpus-a",
        "reason": "rights revoked",
        "requester": "legal@example.org",
        "status": ACTIVE_STATUS,
    }
    params.update(overrides)
    return params


def _ledger(path: Path, *requests) -> WithdrawalLedger:
    ledger = WithdrawalLedger(path)
    for digest, kwargs in requests:
        ledger.record_request(digest, timestamp=STAMP, **kwargs)
    return ledger


def _sources() -> list[dict[str, str]]:
    return [
        {"uri": "datasets/processed/a-corpus", "license": "CC-BY-4.0", "sha256": D1},
        {"uri": "datasets/processed/b-corpus", "license": "PSF-2.0", "sha256": D2},
    ]


def _manifest(**overrides) -> dict:
    params = dict(
        sources=_sources(),
        splits={"train": 10, "validation": 2, "test": 2, "challenge": 1},
        dedup_report={"documents": 15, "exact_duplicates": 0},
        contamination_report={"clean": True, "ngram_size": 13, "overlaps": []},
        token_counts={"general_language": 50},
        license_matrix={"PSF-2.0": {"allowed": True}, "CC-BY-4.0": {"allowed": True}},
        dataset_id="soren-pretrain-test",
        revision=REVISION,
    )
    params.update(overrides)
    return build_manifest(**params)


# ---------------------------------------------------------------------------
# Ledger append / load / audit
# ---------------------------------------------------------------------------


def test_ledger_append_load_and_audit(tmp_path):
    path = tmp_path / "withdrawal_ledger.jsonl"
    ledger = WithdrawalLedger(path)
    assert ledger.records == [] and ledger.denylist == frozenset()

    first = ledger.record_request(D1, timestamp=STAMP, **_kwargs())
    second = ledger.record_request(D2, timestamp=STAMP, **_kwargs(source_id="corpus-b"))

    raw = path.read_bytes()
    assert raw == canonical_json_bytes(first) + b"\n" + canonical_json_bytes(second) + b"\n"
    assert first["schema"] == REQUEST_SCHEMA
    assert first["status"] == ACTIVE_STATUS
    assert first["timestamp"] == STAMP

    reloaded = WithdrawalLedger(path)
    assert reloaded.records == [first, second]
    assert reloaded.denylist == frozenset({D1, D2})

    audit = reloaded.audit()
    assert audit["schema"] == "soren.withdrawal_audit.v1"
    assert audit["request_count"] == 2
    assert audit["active_count"] == 2
    assert audit["denylist"] == sorted([D1, D2])
    assert audit["requests"] == [first, second]
    assert audit["ledger_sha256"] == hashlib.sha256(raw).hexdigest()
    assert audit == reloaded.audit()


def test_ledger_append_is_atomic_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "withdrawal_ledger.jsonl"
    ledger = _ledger(path, (D1, _kwargs()))
    before = path.read_bytes()

    def crash(src, dst):
        raise OSError("simulated crash during replace")

    monkeypatch.setattr("ml.data.withdrawal.os.replace", crash)
    with pytest.raises(OSError, match="simulated crash"):
        ledger.record_request(D2, timestamp=STAMP, **_kwargs(source_id="corpus-b"))
    monkeypatch.undo()

    assert path.read_bytes() == before
    assert ledger.records == WithdrawalLedger(path).records
    assert not list(tmp_path.glob("withdrawal_ledger.jsonl.*.tmp"))


def test_ledger_load_refreshes_external_appends(tmp_path):
    path = tmp_path / "withdrawal_ledger.jsonl"
    ledger = _ledger(path, (D1, _kwargs()))
    other = WithdrawalLedger(path)
    other.record_request(D2, timestamp=STAMP, **_kwargs(source_id="corpus-b"))

    ledger.record_request(D3, timestamp=STAMP, **_kwargs(source_id="corpus-c"))
    assert len(WithdrawalLedger(path).records) == 3
    assert WithdrawalLedger(path).denylist == frozenset({D1, D2, D3})


@pytest.mark.parametrize("corrupt", [
    b"not json\n",
    b"{}\n",
    b"\n",
    canonical_json_bytes({"schema": REQUEST_SCHEMA, "document_sha256": "bad",
                          "source_id": "s", "reason": "r", "requester": "q",
                          "timestamp": STAMP, "status": ACTIVE_STATUS}) + b"\n",
    b'{"document_sha256": "' + D1.encode() + b'"}\n',
    b'{"document_sha256": "' + D1.encode() + b'", "schema": "wrong"}\n',
])
def test_ledger_load_rejects_corrupt_audit_log(tmp_path, corrupt):
    path = tmp_path / "withdrawal_ledger.jsonl"
    path.write_bytes(corrupt)
    with pytest.raises((ValueError, json.JSONDecodeError)):
        WithdrawalLedger(path)


def test_ledger_load_rejects_noncanonical_entry(tmp_path):
    path = tmp_path / "withdrawal_ledger.jsonl"
    entry = _ledger(tmp_path / "valid.jsonl", (D1, _kwargs())).records[0]
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")  # non-canonical spacing
    with pytest.raises(ValueError, match="canonical"):
        WithdrawalLedger(path)


# ---------------------------------------------------------------------------
# Invalid requests are refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("digest, kwargs, match", [
    (None, _kwargs(), "sha256"),
    ("", _kwargs(), "sha256"),
    ("abc", _kwargs(), "sha256"),
    ("A" * 64, _kwargs(), "sha256"),
    ("a" * 63, _kwargs(), "sha256"),
    (123, _kwargs(), "sha256"),
    (D1, _kwargs(reason=""), "reason"),
    (D1, _kwargs(reason="   "), "reason"),
    (D1, _kwargs(reason="<rights issue>"), "placeholder"),
    (D1, _kwargs(reason="tbd"), "placeholder"),
    (D1, _kwargs(source_id=""), "source_id"),
    (D1, _kwargs(requester="unknown"), "placeholder"),
    (D1, _kwargs(status="denied"), "status"),
])
def test_invalid_withdrawal_requests_are_refused(tmp_path, digest, kwargs, match):
    path = tmp_path / "withdrawal_ledger.jsonl"
    ledger = WithdrawalLedger(path)
    with pytest.raises(ValueError, match=match):
        ledger.record_request(digest, timestamp=STAMP, **kwargs)
    assert not path.exists()
    assert ledger.denylist == frozenset()


def test_invalid_timestamp_is_refused(tmp_path):
    ledger = WithdrawalLedger(tmp_path / "withdrawal_ledger.jsonl")
    with pytest.raises(ValueError, match="ISO-8601"):
        ledger.record_request(D1, timestamp="yesterday", **_kwargs())


def test_revoked_request_cancels_denylist_but_preserves_audit(tmp_path):
    path = tmp_path / "withdrawal_ledger.jsonl"
    ledger = _ledger(path, (D1, _kwargs()), (D1, _kwargs(status=REVOKED_STATUS)))
    assert ledger.denylist == frozenset()
    assert ledger.audit()["request_count"] == 2
    assert ledger.audit()["active_count"] == 0
    assert len(WithdrawalLedger(path).records) == 2


# ---------------------------------------------------------------------------
# Denylist detection
# ---------------------------------------------------------------------------


def test_check_denylist_detects_hashes_and_normalized_text(tmp_path):
    ledger = _ledger(tmp_path / "ledger.jsonl", (D1, _kwargs()))
    text = "Private Text\tWith Weird  Spacing"
    text_hash = normalized_content_sha256(text)
    ledger.record_request(text_hash, timestamp=STAMP, **_kwargs(source_id="corpus-text"))

    docs = [
        {"doc_id": "clean", "normalized_content_sha256": D3},
        {"doc_id": "denied-1", "normalized_content_sha256": D1},
        {"doc_id": "denied-text", "text": text.upper()},
        "some other clean text",
    ]
    offending = check_denylist(docs, ledger)
    assert [doc["doc_id"] for doc in offending] == ["denied-1", "denied-text"]
    assert check_denylist(docs[:1] + docs[3:], ledger) == []


def test_check_denylist_rejects_bad_inputs(tmp_path):
    ledger = WithdrawalLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(ValueError, match="ledger is required"):
        check_denylist([], None)
    with pytest.raises(TypeError, match="iterable"):
        check_denylist("one document", ledger)
    with pytest.raises(ValueError, match="sha256"):
        check_denylist([{"normalized_content_sha256": "not-a-hash"}], ledger)


# ---------------------------------------------------------------------------
# Filtered dataset and deterministic report
# ---------------------------------------------------------------------------


def _dataset_payload() -> dict:
    return {
        "samples": ["packed-sample-0", "packed-sample-1"],
        "documents": [
            {"doc_id": "doc-1", "normalized_content_sha256": D1, "text": "withdrawn"},
            {"doc_id": "doc-2", "normalized_content_sha256": D2, "text": "keep me"},
            {"doc_id": "doc-3", "normalized_content_sha256": D3, "text": "keep me too"},
        ],
        "manifest_sha256": "stale-manifest-digest",
        "corpus_id": "test-corpus",
        "split": "train",
    }


def test_filter_withdrawn_removes_document_and_updates_manifest_hash(tmp_path):
    ledger = _ledger(tmp_path / "ledger.jsonl", (D1, _kwargs()))
    payload = _dataset_payload()
    original_documents = list(payload["documents"])

    report = filter_withdrawn(payload, ledger)

    assert report["schema"] == "soren.withdrawal_filter_report.v1"
    assert report["removed_count"] == 1
    assert report["removed_sha256"] == [D1]
    assert report["remaining_document_count"] == 2
    assert report["rebuild_required"] is True
    assert len(report["remaining_manifest_sha256"]) == 64
    filtered = report["filtered_dataset"]
    assert [doc["doc_id"] for doc in filtered["documents"]] == ["doc-2", "doc-3"]
    assert filtered["manifest_sha256"] == report["remaining_manifest_sha256"]
    assert check_denylist(filtered["documents"], ledger) == []
    # Input is not mutated.
    assert payload["documents"] == original_documents
    assert payload["manifest_sha256"] == "stale-manifest-digest"


def test_filter_report_is_deterministic(tmp_path):
    ledger_a = _ledger(tmp_path / "a.jsonl", (D1, _kwargs()))
    ledger_b = _ledger(tmp_path / "b.jsonl", (D1, _kwargs()))
    payload = _dataset_payload()

    first = filter_withdrawn(payload, ledger_a)
    second = filter_withdrawn(payload, ledger_b)
    assert canonical_json_bytes(first) == canonical_json_bytes(second)

    # Surviving manifest hash depends only on the remaining document hashes.
    reordered = dict(payload, documents=list(reversed(payload["documents"])))
    third = filter_withdrawn(reordered, ledger_a)
    assert third["remaining_manifest_sha256"] == first["remaining_manifest_sha256"]
    assert third["removed_count"] == first["removed_count"]


def test_filter_withdrawn_validates_payload(tmp_path):
    ledger = WithdrawalLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(TypeError, match="mapping"):
        filter_withdrawn(["not", "a", "dict"], ledger)
    with pytest.raises(ValueError, match="documents"):
        filter_withdrawn({"samples": []}, ledger)


# ---------------------------------------------------------------------------
# Manifest integration (backward-compatible optional ledger)
# ---------------------------------------------------------------------------


def test_build_manifest_rejects_withdrawn_source():
    ledger = WithdrawalLedger(Path("unused.jsonl"))
    ledger.record_request(D1, timestamp=STAMP, **_kwargs())
    with pytest.raises(ValueError, match="withdrawn source"):
        _manifest(ledger=ledger)
    # Without a ledger the manifest is unchanged (backward compatible).
    assert _manifest(ledger=None) == _manifest()


def test_check_withdrawals_reports_sources_and_documents(tmp_path):
    ledger = _ledger(
        tmp_path / "ledger.jsonl",
        (D1, _kwargs()),
        (D3, _kwargs(source_id="doc-3")),
    )
    findings = check_withdrawals(
        _sources(),
        [{"doc_id": "keep", "normalized_content_sha256": D2},
         {"doc_id": "bad", "normalized_content_sha256": D3}],
        ledger=ledger,
    )
    assert len(findings) == 2
    assert "withdrawn source" in findings[0] and D1 in findings[0]
    assert "withdrawn document" in findings[1] and "bad" in findings[1]

    clean = _ledger(tmp_path / "clean.jsonl", (D4, _kwargs()))
    assert check_withdrawals(_sources(), [{"normalized_content_sha256": D3}], ledger=clean) == []

    with pytest.raises(ValueError, match="ledger is required"):
        check_withdrawals(_sources(), ledger=None)


def test_build_manifest_rejects_withdrawn_documents():
    ledger = WithdrawalLedger(Path("unused.jsonl"))
    ledger.record_request(D3, timestamp=STAMP, **_kwargs())
    documents = [{"doc_id": "bad", "normalized_content_sha256": D3}]
    with pytest.raises(ValueError, match="withdrawn document"):
        _manifest(ledger=ledger, documents=documents)
    assert _manifest(documents=documents) == _manifest()


# ---------------------------------------------------------------------------
# Never deletes source files
# ---------------------------------------------------------------------------


def test_workflow_never_deletes_source_files(tmp_path):
    source = tmp_path / "corpus.txt"
    source.write_text("licensed text that is later withdrawn\n", encoding="utf-8")
    original = source.read_bytes()
    file_digest = hashlib.sha256(original).hexdigest()

    ledger_path = tmp_path / "ledger.jsonl"
    ledger = WithdrawalLedger(ledger_path)
    ledger.record_request(file_digest, timestamp=STAMP, **_kwargs(source_id=source.name))
    payload = {
        "documents": [{"doc_id": "doc", "sha256": file_digest},
                      {"doc_id": "keep", "normalized_content_sha256": D2}],
        "manifest_sha256": "old",
    }
    report = filter_withdrawn(payload, ledger)
    assert report["removed_count"] == 1
    assert check_withdrawals([{"uri": source.name, "license": "MIT", "sha256": file_digest}],
                             ledger=ledger)

    assert source.is_file()
    assert source.read_bytes() == original
    assert ledger_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------------------
# CLI (dry-run by default)
# ---------------------------------------------------------------------------


def _record_args(ledger: Path, digest: str = D1) -> list[str]:
    return [
        "record", "--ledger", str(ledger),
        "--sha256", digest, "--source-id", "corpus-a",
        "--reason", "rights revoked", "--requester", "legal@example.org",
        "--timestamp", STAMP,
    ]


def test_cli_record_is_dry_run_by_default(tmp_path, capsys):
    ledger = tmp_path / "ledger.jsonl"
    assert cli_main(_record_args(ledger)) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["action"] == "record"
    assert payload["request"]["document_sha256"] == D1
    assert not ledger.exists()


def test_cli_record_apply_check_filter_and_audit(tmp_path, capsys):
    ledger = tmp_path / "ledger.jsonl"
    assert cli_main(_record_args(ledger) + ["--apply"]) == 0
    recorded = json.loads(capsys.readouterr().out)
    assert recorded["dry_run"] is False
    assert ledger.is_file()

    dataset = tmp_path / "dataset.json"
    dataset.write_text(
        json.dumps({"documents": _dataset_payload()["documents"], "samples": [], "manifest_sha256": "old"}),
        encoding="utf-8",
    )
    assert cli_main(["check", "--ledger", str(ledger), "--dataset", str(dataset)]) == 1
    check_report = json.loads(capsys.readouterr().out)
    assert check_report["clean"] is False
    assert check_report["offending_count"] == 1
    assert check_report["offending_sha256"] == [D1]

    filtered_path = tmp_path / "filtered.json"
    assert cli_main([
        "filter", "--ledger", str(ledger), "--dataset", str(dataset), "--output", str(filtered_path),
    ]) == 0
    dry_report = json.loads(capsys.readouterr().out)
    assert dry_report["dry_run"] is True
    assert dry_report["removed_count"] == 1
    assert not filtered_path.exists()

    assert cli_main([
        "filter", "--ledger", str(ledger), "--dataset", str(dataset),
        "--output", str(filtered_path), "--apply",
    ]) == 0
    applied = json.loads(capsys.readouterr().out)
    assert applied["dry_run"] is False
    assert applied["remaining_manifest_sha256"] == dry_report["remaining_manifest_sha256"]
    assert [doc["doc_id"] for doc in json.loads(filtered_path.read_text(encoding="utf-8"))["documents"]] == ["doc-2", "doc-3"]

    assert cli_main(["check", "--ledger", str(ledger), "--dataset", str(filtered_path)]) == 0
    assert json.loads(capsys.readouterr().out)["clean"] is True

    assert cli_main(["audit", "--ledger", str(ledger)]) == 0
    audit = json.loads(capsys.readouterr().out)
    assert audit["request_count"] == 1
    assert audit["ledger_sha256"] == recorded["ledger_sha256"]


def test_cli_refuses_invalid_withdrawal_request(tmp_path, capsys):
    ledger = tmp_path / "ledger.jsonl"
    args = _record_args(ledger)
    args[args.index(D1)] = "not-a-sha256"
    assert cli_main(args + ["--apply"]) == 2
    assert "sha256" in capsys.readouterr().err
    assert not ledger.exists()


def test_cli_check_and_filter_pt_dataset(tmp_path, capsys):
    pytest.importorskip("torch")
    from ml.data.serialization import save_dataset

    ledger_path = tmp_path / "ledger.jsonl"
    _ledger(ledger_path, (D1, _kwargs()))
    dataset = tmp_path / "train.pt"
    save_dataset(_dataset_payload(), dataset)

    assert cli_main(["check", "--ledger", str(ledger_path), "--dataset", str(dataset)]) == 1
    assert json.loads(capsys.readouterr().out)["offending_count"] == 1

    output = tmp_path / "train_clean.pt"
    assert cli_main([
        "filter", "--ledger", str(ledger_path), "--dataset", str(dataset),
        "--output", str(output), "--apply",
    ]) == 0
    from ml.data.serialization import load_dataset

    assert load_dataset(output)["manifest_sha256"] == json.loads(capsys.readouterr().out)["remaining_manifest_sha256"]
    assert cli_main(["check", "--ledger", str(ledger_path), "--dataset", str(output)]) == 0
