#!/usr/bin/env python3
"""Soren WP09: dataset manifest determinism, split isolation, contamination, tokenizer binding."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ml.data.soren_dataset_manifest import (
    SCHEMA,
    build_manifest,
    canonical_json_bytes,
    check_contamination,
    check_split_isolation,
    manifest_sha256,
    tokenizer_round_trip,
    verify_manifest,
    write_manifest,
)
from scripts.build_soren_dataset_manifest import main as cli_main

REVISION = "0123456789abcdef0123456789abcdef01234567"


def _sources() -> list[dict[str, str]]:
    return [
        {"uri": "datasets/processed/b-corpus", "license": "CC-BY-4.0", "sha256": "b" * 64},
        {"uri": "datasets/processed/a-corpus", "license": "PSF-2.0", "sha256": "a" * 64},
    ]


def _manifest(**overrides) -> dict:
    kwargs = dict(
        sources=_sources(),
        splits={"train": 10, "validation": 2, "test": 2, "challenge": 1},
        dedup_report={"documents": 20, "exact_duplicates": 2, "near_duplicates": 1},
        contamination_report={"clean": True, "ngram_size": 13, "overlaps": []},
        token_counts={"general_language": 50, "code": 100},
        license_matrix={"PSF-2.0": {"allowed": True}, "CC-BY-4.0": {"allowed": True}},
        dataset_id="soren-pretrain-test",
        revision=REVISION,
    )
    kwargs.update(overrides)
    return build_manifest(**kwargs)


# ---------------------------------------------------------------------------
# Manifest v1: schema, determinism, validation
# ---------------------------------------------------------------------------


def test_build_manifest_matches_schema_v1():
    manifest = _manifest()

    assert manifest["schema"] == SCHEMA
    assert set(manifest) == {
        "schema", "dataset_id", "revision", "sources", "splits",
        "dedup_report_sha256", "contamination_report_sha256",
        "token_count_by_domain", "license_matrix_sha256",
    }
    assert set(manifest["splits"]) == {"train", "validation", "test", "challenge"}
    # sources and token counts are emitted in sorted order regardless of input order
    assert [s["uri"] for s in manifest["sources"]] == sorted(s["uri"] for s in _sources())
    assert list(manifest["token_count_by_domain"]) == ["code", "general_language"]
    assert len(manifest["dedup_report_sha256"]) == 64


def test_build_manifest_is_deterministic():
    first = _manifest()
    second = _manifest(
        sources=list(reversed(_sources())),
        token_counts={"code": 100, "general_language": 50},
        dedup_report={"near_duplicates": 1, "exact_duplicates": 2, "documents": 20},
    )

    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert manifest_sha256(first) == manifest_sha256(second)


def test_build_manifest_identity_can_travel_with_sources():
    wrapped = build_manifest(
        {"dataset_id": "soren-pretrain-test", "revision": REVISION, "items": _sources()},
        {"train": 10, "validation": 2, "test": 2, "challenge": 1},
        {"documents": 20, "exact_duplicates": 2, "near_duplicates": 1},
        {"clean": True, "ngram_size": 13, "overlaps": []},
        {"general_language": 50, "code": 100},
        {"PSF-2.0": {"allowed": True}, "CC-BY-4.0": {"allowed": True}},
    )
    assert wrapped == _manifest()


def test_build_manifest_accepts_existing_digests_and_bytes():
    digest = "c" * 64
    manifest = _manifest(dedup_report=digest, license_matrix=b"license text")
    assert manifest["dedup_report_sha256"] == digest
    assert manifest["license_matrix_sha256"] != digest
    assert len(manifest["license_matrix_sha256"]) == 64


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"dataset_id": "<hub commit>"}, "placeholder"),
        ({"revision": "unknown"}, "placeholder"),
        ({"dataset_id": ""}, "required"),
        ({"sources": [{"uri": "x", "license": "MIT", "sha256": "A" * 64}]}, "sha256"),
        ({"sources": [{"uri": "x", "license": "MIT", "sha256": "abc"}]}, "sha256"),
        ({"sources": [{"uri": "x", "license": "", "sha256": "a" * 64}]}, "license"),
        ({"sources": _sources() + [_sources()[0]]}, "duplicate source uri"),
        ({"splits": {"train": 1, "validation": 1, "test": 1, "challenge": 0, "val": 1}}, "unknown split"),
        ({"splits": {"train": 1, "validation": 1, "test": 1}}, "missing split"),
        ({"splits": {"train": -1, "validation": 1, "test": 1, "challenge": 0}}, "non-negative"),
        ({"splits": {"train": True, "validation": 1, "test": 1, "challenge": 0}}, "non-negative"),
    ],
)
def test_build_manifest_rejects_invalid_inputs(overrides, match):
    with pytest.raises(ValueError, match=match):
        _manifest(**overrides)


# ---------------------------------------------------------------------------
# Atomic write and verification
# ---------------------------------------------------------------------------


def test_write_manifest_is_canonical_and_verifiable(tmp_path):
    manifest = _manifest()
    path = tmp_path / "nested" / "dataset_manifest.json"

    digest = write_manifest(path, manifest)

    assert path.read_bytes() == canonical_json_bytes(manifest)
    assert digest == manifest_sha256(manifest)
    assert verify_manifest(path) == digest
    assert verify_manifest(path, digest) == digest
    assert json.loads(path.read_text(encoding="utf-8")) == manifest


def test_verify_detects_tampering(tmp_path):
    path = tmp_path / "dataset_manifest.json"
    digest = write_manifest(path, _manifest())

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["splits"]["train"] += 1
    path.write_bytes(canonical_json_bytes(payload))  # still structurally valid

    with pytest.raises(ValueError, match="digest mismatch"):
        verify_manifest(path, digest)

    del payload["sources"]
    path.write_bytes(canonical_json_bytes(payload))
    with pytest.raises(ValueError, match="missing fields"):
        verify_manifest(path)


def test_verify_rejects_non_canonical_file(tmp_path):
    path = tmp_path / "dataset_manifest.json"
    write_manifest(path, _manifest())
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical"):
        verify_manifest(path)


def test_write_manifest_is_atomic_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "dataset_manifest.json"
    write_manifest(path, _manifest())
    before = path.read_bytes()

    def crash(src, dst):
        raise OSError("simulated crash during replace")

    monkeypatch.setattr("ml.data.soren_dataset_manifest.os.replace", crash)
    with pytest.raises(OSError, match="simulated crash"):
        write_manifest(path, _manifest(splits={"train": 99, "validation": 0, "test": 0, "challenge": 0}))
    monkeypatch.undo()

    assert path.read_bytes() == before
    assert not list(tmp_path.glob("dataset_manifest.json.*.tmp"))


# ---------------------------------------------------------------------------
# Split isolation (document level)
# ---------------------------------------------------------------------------


def _long_doc(prefix: str, length: int = 60) -> str:
    return " ".join(f"{prefix}{index}" for index in range(length))


def test_split_isolation_detects_identical_document():
    shared = "The same document appears in two splits, which is a leak. " * 3
    findings = check_split_isolation({"train": [shared], "test": [shared]})

    assert len(findings) == 1
    assert "exact duplicate" in findings[0]
    assert "train[0]" in findings[0] and "test[0]" in findings[0]


def test_split_isolation_detects_near_duplicate():
    base = _long_doc("word")
    words = base.split()
    words[30] = "mutated"
    near = " ".join(words)

    findings = check_split_isolation({"train": [base], "validation": [near]})

    assert len(findings) == 1
    assert "near-duplicate" in findings[0]
    assert "jaccard=" in findings[0]


def test_split_isolation_respects_threshold():
    base = _long_doc("word")
    words = base.split()
    for index in range(20, 30):
        words[index] = f"edited{index}"
    edited = " ".join(words)

    assert check_split_isolation({"train": [base], "test": [edited]}) == []
    assert check_split_isolation(
        {"train": [base], "test": [edited]}, jaccard_threshold=0.3
    )


def test_split_isolation_clean_for_disjoint_splits():
    findings = check_split_isolation({
        "train": [_long_doc("alpha"), _long_doc("beta")],
        "validation": [_long_doc("gamma")],
        "test": [_long_doc("delta")],
    })
    assert findings == []


def test_split_isolation_ignores_within_split_duplicates():
    document = _long_doc("dup")
    assert check_split_isolation({"train": [document, document]}) == []


def test_split_isolation_accepts_document_mappings():
    shared = _long_doc("map")
    findings = check_split_isolation({
        "train": [{"doc_id": "doc-1", "text": shared}],
        "test": [{"doc_id": "doc-2", "content": shared}],
    })
    assert len(findings) == 1
    assert "doc-1" in findings[0] and "doc-2" in findings[0]


# ---------------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------------


def test_contamination_detects_ngram_overlap():
    benchmark = _long_doc("bench", length=40)
    leaked_span = " ".join(benchmark.split()[10:30])
    train = "ordinary preamble text " + leaked_span + " ordinary trailing text"

    findings = check_contamination([train], [benchmark], n=13)

    assert len(findings) == 1
    assert "train[0]" in findings[0] and "benchmark[0]" in findings[0]
    assert "13-gram" in findings[0]


def test_contamination_detects_exact_copy_and_clean_text():
    benchmark = _long_doc("bench", length=40)

    exact = check_contamination([benchmark], [benchmark], n=13)
    assert exact and "benchmark[0]" in exact[0]

    clean = check_contamination([_long_doc("other", length=40)], [benchmark], n=13)
    assert clean == []


def test_contamination_rejects_invalid_ngram():
    with pytest.raises(ValueError, match="positive integer"):
        check_contamination(["a b c"], ["a b c"], n=0)


def test_checks_reject_bare_strings_as_document_collections():
    with pytest.raises(TypeError, match="sequence"):
        check_split_isolation({"train": "one document"})
    with pytest.raises(TypeError, match="iterable"):
        check_contamination("one document", ["benchmark text"])


# ---------------------------------------------------------------------------
# Tokenizer round-trip
# ---------------------------------------------------------------------------


def test_tokenizer_round_trip_reports_unavailable_tokenizer(tmp_path):
    problems = tokenizer_round_trip(tmp_path / "missing-tokenizer.json", ["hello world"])
    assert len(problems) == 1
    assert "unavailable" in problems[0] and "skipped" in problems[0]


def test_tokenizer_round_trip_reports_invalid_tokenizer(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{}", encoding="utf-8")
    problems = tokenizer_round_trip(broken, ["hello world"])
    assert len(problems) == 1
    assert "unavailable" in problems[0] and "skipped" in problems[0]


def _tiny_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "Soren learns to read and write from carefully licensed text. " * 20
        + "Café naïve résumé; Καλημέρα κόσμε; 你好，世界; مرحبا بالعالم; 🙂\n" * 10
        + "def f(x):\n\treturn x + 1\n"
        + "0123456789 !@#$%^&*()[]{}<>?/\\|~`'\"\n",
        encoding="utf-8",
    )
    return corpus


def test_tokenizer_round_trip_with_versioned_tiny_tokenizer(tmp_path):
    pytest.importorskip("tokenizers")
    from ml.tokenizer.schema import build_versioned_bpe_tokenizer, save_versioned_tokenizer

    tokenizer, metadata = build_versioned_bpe_tokenizer([_tiny_corpus(tmp_path)], vocab_size=400)
    path = tmp_path / "tokenizer_veyra_test.json"
    save_versioned_tokenizer(tokenizer, metadata, path)

    samples = [
        "hello world",
        "Soren learns.",
        "café 世界 🙂",
        "def f(x):\n\treturn x + 1\n",
        "numbers 0123456789",
        " leading and trailing ",
        "tabs\tand\r\nnewlines\n",
    ]
    assert tokenizer_round_trip(path, samples) == []
    assert tokenizer_round_trip(path, []) == ["no samples provided; round-trip check skipped"]


def test_tokenizer_round_trip_reports_legacy_trainer_limits(tmp_path):
    """A legacy ByteLevel(add_prefix_space=True) tokenizer is not lossless.

    Documented reason: it prefixes a space to text that does not start with one,
    so decoding returns that extra leading space. The check must report this,
    never silently pass it. The legacy configuration is built explicitly here so
    this test keeps guarding the checker even though ``train_tokenizer`` itself
    was repaired to be lossless (see docs/SOREN_TOKENIZER_TRIAGE.md).
    """
    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["legacy corpus text " * 50],
        trainer=trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=["</s>", "<pad>", "<unk>"],
            min_frequency=2,
        ),
    )
    path = tmp_path / "legacy_tokenizer.json"
    tokenizer.save(str(path))

    problems = tokenizer_round_trip(path, ["hello world"])

    assert len(problems) == 1
    assert "round-trip mismatch" in problems[0]
    assert "first difference at char 0" in problems[0]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_config(tmp_path: Path, source_name: str = "corpus.txt") -> Path:
    source = tmp_path / source_name
    source.write_text("licensed text for the manifest example\n", encoding="utf-8")
    report = tmp_path / "dedup_report.json"
    report.write_text(json.dumps({"documents": 3, "exact_duplicates": 0}), encoding="utf-8")
    config = tmp_path / "dataset_manifest.yaml"
    config.write_text(
        f"""
dataset_id: soren-cli-test
revision: {REVISION}
sources:
  - uri: {source.as_posix()}
    license: MIT
splits: {{train: 1, validation: 1, test: 1, challenge: 0}}
dedup_report: {report.as_posix()}
contamination_report: {{clean: true, ngram_size: 13, overlaps: []}}
token_counts: {{code: 7}}
license_matrix: {{MIT: {{allowed: true}}}}
""",
        encoding="utf-8",
    )
    return config


def test_cli_prints_manifest(tmp_path, capsys):
    config = _cli_config(tmp_path)

    assert cli_main(["--config", str(config)]) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == SCHEMA
    assert payload["sources"][0]["uri"] == (tmp_path / "corpus.txt").as_posix()
    assert len(payload["sources"][0]["sha256"]) == 64


def test_cli_writes_verified_manifest(tmp_path, capsys):
    config = _cli_config(tmp_path)
    output = tmp_path / "out" / "dataset_manifest.json"

    assert cli_main(["--config", str(config), "--output", str(output)]) == 0

    assert "wrote" in capsys.readouterr().out
    digest = verify_manifest(output)
    assert digest == manifest_sha256(json.loads(output.read_text(encoding="utf-8")))


def test_cli_missing_source_is_a_clear_error(tmp_path, capsys):
    config = _cli_config(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace("corpus.txt", "does-not-exist.txt"),
        encoding="utf-8",
    )

    assert cli_main(["--config", str(config)]) == 2

    error = capsys.readouterr().err
    assert "path not found" in error
    assert "does-not-exist.txt" in error


def test_cli_missing_report_is_a_clear_error(tmp_path, capsys):
    config = _cli_config(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace("dedup_report.json", "missing-report.json"),
        encoding="utf-8",
    )

    assert cli_main(["--config", str(config)]) == 2
    assert "dedup_report file not found" in capsys.readouterr().err
