"""WP51: production 32k tokenizer from a streamed licensed corpus slice.

No downloads: every record iterable below is an in-memory fake, and the HF
``load_dataset`` entry point is replaced by a recording stub. Tokenizer
training itself runs on tiny slices with a small requested vocab (512) --
the production defaults (32768 requested, <= 200 MB streamed) are exercised
by the dispatch workflow, not here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from ml.data.corpus_sources import get_source
from ml.tokenizer.artifacts import SOREN_SPECIAL_TOKENS, load_tokenizer_release
from ml.tokenizer.soren_tokenizer import EXPECTED_SPECIAL_TOKEN_IDS
from ml.tokenizer.streaming_train import (
    MB,
    stream_records_to_tempfile,
    train_tokenizer_from_stream,
)
from scripts.train_prod_tokenizer import iter_source_texts, main

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

_BLOCK = (
    "The quick brown fox jumps over the lazy dog near the river bank. "
    "Machine learning models learn patterns from data using mathematical "
    "optimization and careful evaluation of every hypothesis.\n"
    "def greet(name: str) -> str:\n"
    "\treturn f'Hello, {name}!'\n"
    "Mathematics: sum_{i=1}^{n} i = n*(n+1)/2; integral of e^{-x^2} is "
    "approximately 0.8862269254527579 for x from 0 to infinity.\n"
    "Multilingual: cafe\u0301 Καλημέρα κόσμε! こんにちは世界！ "
    "مرحبا بالعالم! שלום עולם! Привет мир! 🙂🚀\n"
    "Numbers 0123456789 and dates 2026-12-26 stay exact.\n"
)


def _records(count: int = 12) -> list[str]:
    return [_BLOCK * 3 for _ in range(count)]


class _CountingIterable:
    """Fake record stream that records how far it was consumed."""

    def __init__(self, records: list[str]) -> None:
        self._records = records
        self.consumed = 0

    def __iter__(self):
        for record in self._records:
            self.consumed += 1
            yield record


class _RecordingLoader:
    """Stand-in for ``datasets.load_dataset``: records calls, streams fakes."""

    def __init__(self, records: list[dict]) -> None:
        self._records = records
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return iter(list(self._records))


# ---------------------------------------------------------------------------
# streaming_train: temp-file chunking
# ---------------------------------------------------------------------------


def test_stream_to_tempfile_chunks_records_and_hashes_slice():
    records = ["alpha beta gamma " * 20, "delta epsilon zeta " * 20, "eta theta iota " * 20]
    streamed = stream_records_to_tempfile(iter(records), max_mb=1.0)
    try:
        content = streamed.path.read_text(encoding="utf-8")
        assert content == "\n\n".join(records)
        expected_bytes = content.encode("utf-8")
        assert streamed.bytes_written == len(expected_bytes)
        assert streamed.chars_written == len(content)
        assert streamed.corpus_sha256 == hashlib.sha256(expected_bytes).hexdigest()
        assert streamed.records_seen == 3
        assert streamed.records_written == 3
        assert streamed.records_skipped == 0
        assert streamed.capped is False
        assert streamed.sample_text == content[:4096]
    finally:
        streamed.path.unlink(missing_ok=True)


def test_stream_to_tempfile_skips_non_text_and_whitespace():
    streamed = stream_records_to_tempfile(
        iter(["real text " * 30, "  \n\t  ", None, 42, "more real text " * 30]),
        max_mb=1.0,
    )
    try:
        assert streamed.records_seen == 5
        assert streamed.records_written == 2
        assert streamed.records_skipped == 3
        assert streamed.has_non_whitespace is True
    finally:
        streamed.path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# streaming_train: full publish + verify path
# ---------------------------------------------------------------------------


def test_streaming_train_publishes_verified_release(tmp_path):
    report = train_tokenizer_from_stream(
        iter(_records()),
        vocab_size=512,
        max_mb=1.0,
        release_root=tmp_path / "releases",
        release_version="soren-prod-test-512",
        source={"key": "fake-source", "hf_dataset_id": "fake/dataset", "revision": "r" * 40},
        license_review_ref="review-2026-12-27-wp51-test",
    )

    assert report["requested_vocab_size"] == 512
    assert report["actual_vocab_size"] <= 512  # honest: never above requested
    assert report["records_written"] == 12
    assert report["corpus_bytes"] > 0
    assert report["corpus_sha256"] == report["corpus_sha256_sampled"]
    assert report["corpus_sha256"] == report["manifest"]["training_config"]["corpus_sha256"]
    assert report["verification"]["passed"] is True
    assert report["special_token_ids"] == EXPECTED_SPECIAL_TOKEN_IDS

    tokenizer, manifest = load_tokenizer_release(
        report["release_path"], expected_fingerprint=report["tokenizer_sha256"]
    )
    assert manifest["training_config"]["requested_vocab_size"] == 512
    assert manifest["training_config"]["actual_vocab_size"] == tokenizer.get_vocab_size()
    assert manifest["training_config"]["license_review_ref"] == "review-2026-12-27-wp51-test"
    assert manifest["training_config"]["source"]["revision"] == "r" * 40
    assert manifest["validation"]["passed"] is True
    for token, expected_id in EXPECTED_SPECIAL_TOKEN_IDS.items():
        assert tokenizer.token_to_id(token) == expected_id
    for sample in ("", "  leading\n\ntrailing \t ", "<s><|system|>\nHi<|eot|></s>", "café 🙂 세계"):
        ids = tokenizer.encode(sample, add_special_tokens=False).ids
        assert tokenizer.decode(ids, skip_special_tokens=False) == sample


def test_streaming_train_actual_vocab_reported_below_request_when_slice_small(tmp_path):
    # Repetitive tiny slice: 4096 requested, actual must be reported, not faked.
    report = train_tokenizer_from_stream(
        iter(["alpha beta gamma delta epsilon zeta eta theta.\n" * 30] * 4),
        vocab_size=4096,
        max_mb=1.0,
        release_root=tmp_path / "releases",
        release_version="soren-prod-honesty",
    )
    assert report["requested_vocab_size"] == 4096
    assert report["actual_vocab_size"] < 4096
    assert report["vocab_size_warning"]  # non-None, explains the shortfall
    assert report["actual_vocab_size"] == report["manifest"]["vocabulary_size"]


# ---------------------------------------------------------------------------
# streaming_train: refusals and cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("records", [[], [""], ["  \n\t  ", "   "], [None, 7]])
def test_streaming_train_refuses_empty_stream(tmp_path, records):
    with pytest.raises(ValueError, match="empty"):
        train_tokenizer_from_stream(
            iter(records),
            vocab_size=512,
            max_mb=1.0,
            release_root=tmp_path / "releases",
        )
    assert not (tmp_path / "releases").exists()


def test_streaming_train_refuses_too_small_slice(tmp_path):
    # < 200 chars after streaming: enforced by train_tokenizer downstream.
    with pytest.raises(ValueError, match="too short"):
        train_tokenizer_from_stream(
            iter(["tiny slice"]),
            vocab_size=512,
            max_mb=1.0,
            release_root=tmp_path / "releases",
        )
    assert not (tmp_path / "releases").exists()


def test_streaming_train_max_mb_cap_stops_consumption(tmp_path):
    total = 200
    source_records = _CountingIterable(_records(total))
    report = train_tokenizer_from_stream(
        source_records,
        vocab_size=512,
        max_mb=0.01,  # ~10 KiB: only the first few records fit
        release_root=tmp_path / "releases",
        release_version="soren-prod-capped",
    )
    cap_bytes = int(0.01 * MB)
    assert report["corpus_bytes"] <= cap_bytes
    assert report["records_written"] < total
    assert report["capped"] is True
    # The stream was NOT drained: at most one extra (rejected) record pulled.
    assert source_records.consumed < total
    assert source_records.consumed <= report["records_written"] + 1
    assert report["actual_vocab_size"] <= 512


def test_streaming_train_rejects_nonpositive_max_mb(tmp_path):
    with pytest.raises(ValueError, match="max_mb"):
        train_tokenizer_from_stream(
            iter(_records(2)), vocab_size=512, max_mb=0, release_root=tmp_path / "r"
        )


# ---------------------------------------------------------------------------
# CLI: plan / dry-run / license gate (recording loader proves no execution)
# ---------------------------------------------------------------------------


def test_cli_dry_run_executes_nothing_and_prints_exact_plan(tmp_path, capsys):
    source = get_source("cosmopedia-web-samples-v2")
    loader = _RecordingLoader([{"text": _BLOCK}])
    rc = main(
        [
            "--source", source.key,
            "--license-review-ref", "review-2026-12-27-wp51-test",
            "--vocab-size", "32768",
            "--max-mb", "200",
            "--release-root", str(tmp_path / "releases"),
        ],
        load_dataset_fn=loader,
    )
    assert rc == 0
    assert loader.calls == []  # dry-run streamed nothing
    out = capsys.readouterr().out
    assert source.hf_dataset_id in out
    assert source.revision in out
    assert "requested_vocab_size=32768" in out
    assert "[dry-run]" in out
    assert not (tmp_path / "releases").exists()


def test_cli_requires_license_review_ref(tmp_path, capsys):
    loader = _RecordingLoader([{"text": _BLOCK}])
    for argv in (
        ["--source", "cosmopedia-web-samples-v2"],
        ["--source", "cosmopedia-web-samples-v2", "--license-review-ref", "   "],
        ["--source", "cosmopedia-web-samples-v2", "--license-review-ref", "", "--execute"],
    ):
        assert main(argv, load_dataset_fn=loader) == 2
    assert loader.calls == []
    assert "--license-review-ref" in capsys.readouterr().err


def test_cli_unknown_and_nonstreamable_sources_refused(tmp_path):
    loader = _RecordingLoader([])
    assert main(
        ["--source", "no-such-source", "--license-review-ref", "r1"],
        load_dataset_fn=loader,
    ) == 2
    # 'pile' is cataloged but explicitly not streamable.
    assert main(
        ["--source", "pile", "--license-review-ref", "r1"],
        load_dataset_fn=loader,
    ) == 2
    assert loader.calls == []


def test_cli_execute_streams_via_recording_loader_and_records_review(tmp_path, capsys):
    source = get_source("cosmopedia-web-samples-v2")
    loader = _RecordingLoader([{"text": _BLOCK * 3} for _ in range(6)])
    rc = main(
        [
            "--source", source.key,
            "--license-review-ref", "review-2026-12-27-wp51-test",
            "--vocab-size", "512",
            "--max-mb", "1",
            "--release-root", str(tmp_path / "releases"),
            "--release-version", "soren-prod-cli-512",
            "--execute",
        ],
        load_dataset_fn=loader,
    )
    assert rc == 0
    assert len(loader.calls) == 1
    args, kwargs = loader.calls[0]
    assert args[0] == source.hf_dataset_id
    assert kwargs["streaming"] is True
    assert kwargs["revision"] == source.revision

    out = capsys.readouterr().out
    assert "release_path:" in out
    release = tmp_path / "releases" / "soren-prod-cli-512"
    manifest = json.loads((release / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["training_config"]
    assert config["license_review_ref"] == "review-2026-12-27-wp51-test"
    assert config["source"]["hf_dataset_id"] == source.hf_dataset_id
    assert config["source"]["revision"] == source.revision
    assert config["requested_vocab_size"] == 512
    assert config["actual_vocab_size"] <= 512
    assert manifest["special_token_ids"] == EXPECTED_SPECIAL_TOKEN_IDS
    assert SOREN_SPECIAL_TOKENS[0] == "</s>"


def test_iter_source_texts_joins_fields_and_skips_empty():
    source = get_source("gsm8k-main")  # text_fields=("question", "answer")
    texts = list(
        iter_source_texts(
            source,
            [
                {"question": "What is 2+2?", "answer": "4", "junk": 1},
                {"question": "  ", "answer": ""},
                {"question": None},
                "plain string record",
                123,
            ],
        )
    )
    assert texts == ["What is 2+2?\n\n4", "plain string record"]


# ---------------------------------------------------------------------------
# Workflow + gitignore guards (tokenizer files must never be committed)
# ---------------------------------------------------------------------------


def test_workflow_dispatches_training_and_uploads_release():
    workflow = (
        REPOSITORY_ROOT / ".github" / "workflows" / "train-tokenizer.yml"
    ).read_text(encoding="utf-8")
    assert "workflow_dispatch" in workflow
    assert "runs-on: ubuntu-22.04" in workflow
    assert '"tokenizers==0.21.0"' in workflow
    assert "datasets" in workflow and "huggingface_hub" in workflow
    assert "train_prod_tokenizer.py" in workflow and "--execute" in workflow
    assert "license_review_ref" in workflow
    assert "secrets.HF_TOKEN" in workflow
    assert "hf upload eliosmernica15/soren-datasets" in workflow
    assert "tokenizers/$VERSION/" in workflow or 'tokenizers/${VERSION}' in workflow or "tokenizers/$VERSION" in workflow
    assert "sha256sum" in workflow
    assert 'default: "100"' in workflow  # bounded max-mb default


def test_tokenizer_artifacts_are_gitignored():
    gitignore = (REPOSITORY_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "artifacts/tokenizers/" in gitignore
