#!/usr/bin/env python3
"""Tests for versioned tokenizer schema, chat templates, PII/corruption/contamination filters, and corpus registry."""
from __future__ import annotations

from pathlib import Path
import pytest

from ml.data.corpus_registry import ModularCorpusRegistry, SourceDocumentRecord
from ml.data.filters import (
    detect_benchmark_contamination,
    detect_corruption,
    identify_language,
    scan_and_redact_pii,
)
from ml.tokenizer.schema import (
    SPECIAL_TOKENS,
    VeyraChatTemplate,
    build_versioned_bpe_tokenizer,
    save_versioned_tokenizer,
    verify_tokenizer_checkpoint_binding,
)
from ml.tokenizer.train_tokenizer import train_tokenizer


def _create_diverse_corpus(path: Path) -> Path:
    corpus_text = (
        "Natural language reasoning requires clarity, factual grounding, and verifiable mathematical logic.\n"
        "Multilingual text: Përshëndetje nga Mitrovica! Bonjour le monde, comment ça va? Hola mundo, ¿qué tal? "
        "Привет мир! こんにちは世界! مرحبا بالعالم!\n"
        "Source code:\n"
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
        "Mathematics: ∀x ∈ ℝ, ∫_0^∞ e^{-x^2} dx = √π / 2 ≈ 0.8862269254527579; x^2 + 2x + 1 = (x + 1)^2.\n"
        'Structured JSON: {"model": "Veyra-005", "layers": 6, "gqa": true, "metrics": [0.98, 1.0, 42]}\n'
    ) * 8
    path.write_text(corpus_text, encoding="utf-8")
    return path


def test_versioned_tokenizer_roundtrip_across_all_modalities(tmp_path: Path):
    corpus_path = _create_diverse_corpus(tmp_path / "corpus.txt")
    tok, meta = build_versioned_bpe_tokenizer([corpus_path], vocab_size=600, min_frequency=1)
    saved = save_versioned_tokenizer(tok, meta, tmp_path / "tok_v5.json")

    assert saved["vocab_size"] == tok.get_vocab_size()
    # Special token IDs preserved deterministically
    for sp, expected_id in SPECIAL_TOKENS.id_map().items():
        assert tok.token_to_id(sp) == expected_id

    test_cases = [
        "The quick brown fox jumps over 12345 lazy dogs.",
        "Përshëndetje! Καλημέρα! こんにちは! 🌍🚀",
        "def add(a: int, b: int) -> int:\n    return a + b",
        "∑_{i=1}^{n} i = n*(n+1)/2; ∂f/∂x = 2x + √5",
        '{"tool": "calculator", "args": {"expr": "(17 * 6) + 4"}, "valid": true}',
        "Long sequence test. " * 120,
    ]
    for sample in test_cases:
        enc = tok.encode(sample, add_special_tokens=False)
        dec = tok.decode(enc.ids, skip_special_tokens=False)
        assert dec == sample

    # Individual digit splitting check: "2026" should produce >= 4 tokens
    digit_enc = tok.encode("2026", add_special_tokens=False)
    assert len(digit_enc.ids) == 4


def test_chat_template_and_exact_response_masking(tmp_path: Path):
    corpus_path = _create_diverse_corpus(tmp_path / "corpus.txt")
    tok, meta = build_versioned_bpe_tokenizer([corpus_path], vocab_size=500, min_frequency=1)
    save_versioned_tokenizer(tok, meta, tmp_path / "tok_v5.json")

    tpl = VeyraChatTemplate()
    messages = [
        {"role": "system", "content": "You are Veyra, a verifiable assistant."},
        {"role": "user", "content": "Compute 17 * 6 using calculator."},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "calc", "arguments": {"expr": "17*6"}}]},
        {"role": "tool_result", "content": {"result": 102}},
        {"role": "assistant", "content": "17 multiplied by 6 equals 102."},
    ]
    rendered = tpl.format_messages(messages, add_generation_prompt=False)
    assert "<|system|>" in rendered
    assert "<|tool_call|>" in rendered
    assert "<|tool_result|>" in rendered

    input_ids, labels = tpl.encode_supervised_conversation(tok, messages, ignore_index=-1)
    assert len(input_ids) == len(labels)
    supervised_ids = [tok_id for tok_id in labels if tok_id != -1]
    supervised_text = tok.decode(supervised_ids, skip_special_tokens=False)
    # System, user, and tool_result text MUST NOT appear in supervised targets
    assert "You are Veyra" not in supervised_text
    assert "Compute 17 * 6" not in supervised_text
    assert '{"result": 102}' not in supervised_text
    # Assistant responses MUST appear in supervised targets
    assert "17 multiplied by 6 equals 102." in supervised_text
    assert '"name": "calc"' in supervised_text


def test_tokenizer_checkpoint_binding_rejects_mismatch(tmp_path: Path):
    corpus_path = _create_diverse_corpus(tmp_path / "corpus.txt")
    tok, meta = build_versioned_bpe_tokenizer([corpus_path], vocab_size=500, min_frequency=1)
    saved = save_versioned_tokenizer(tok, meta, tmp_path / "tok.json")

    ok = verify_tokenizer_checkpoint_binding(
        tmp_path / "tok.json",
        {"tokenizer_sha256": saved["tokenizer_sha256"], "vocab_size": saved["vocab_size"]},
    )
    assert ok["compatible"] is True

    with pytest.raises(ValueError, match="digest mismatch"):
        verify_tokenizer_checkpoint_binding(
            tmp_path / "tok.json",
            {"tokenizer_sha256": "0" * 64, "vocab_size": saved["vocab_size"]},
        )

    with pytest.raises(ValueError, match="vocab_size"):
        verify_tokenizer_checkpoint_binding(
            tmp_path / "tok.json",
            {"tokenizer_sha256": saved["tokenizer_sha256"], "vocab_size": 9999},
        )


def test_production_tokenizer_rejects_missing_or_tiny_corpus(tmp_path: Path):
    tiny = tmp_path / "tiny.txt"
    tiny.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="synthetic"):
        train_tokenizer(tiny, vocab_size=300, allow_synthetic_for_testing=False)


def test_pii_corruption_contamination_and_modular_corpus_registry(tmp_path: Path):
    raw_pii = "Contact user@example.org or SSN 123-45-6789 with key sk-1234567890abcdefghij."
    scrubbed, counts = scan_and_redact_pii(raw_pii, redact=True)
    assert "user@example.org" not in scrubbed
    assert "123-45-6789" not in scrubbed
    assert "sk-1234567890" not in scrubbed
    assert counts["email"] == 1 and counts["ssn"] == 1 and counts["api_key"] == 1

    assert detect_corruption("bad\x00byte")["corrupted"] is True
    assert identify_language("def foo(x):\n    import os\n    return x + 1")["language"] == "code"

    contam = detect_benchmark_contamination(
        ["This training passage embeds the exact benchmark problem statement for testing contamination checks."],
        ["the exact benchmark problem statement for testing contamination checks"],
        ngram_size=6,
    )
    assert contam["clean"] is False

    # Modular corpus ingestion + mixture sampling
    corpus_path = _create_diverse_corpus(tmp_path / "corpus.txt")
    tok, meta = build_versioned_bpe_tokenizer([corpus_path], vocab_size=500, min_frequency=1)
    tok_path = tmp_path / "tok.json"
    save_versioned_tokenizer(tok, meta, tok_path)

    registry = ModularCorpusRegistry(registry_path=tmp_path / "registry.json")
    docs_code = [
        SourceDocumentRecord(
            doc_id=f"code_{i}",
            domain="code",
            title=f"Module {i}",
            text=f"def compute_{i}(x: int, y: int) -> int:\n    '''Compute linear combination {i} safely.'''\n    result = (x * {i + 2}) + (y * {i + 3})\n    return result\n" * 3,
            origin="veyra-authored",
            source_url="https://github.com/eliosmernica15/veyra-labs",
            license="MIT",
            rights_verified=True,
            acquisition_method="local_authored",
            acquisition_date="2026-12-06",
            attribution="Veyra Labs",
            dataset_version="v1.0-code",
        )
        for i in range(6)
    ]
    docs_math = [
        SourceDocumentRecord(
            doc_id=f"math_{i}",
            domain="mathematics",
            title=f"Theorem {i}",
            text=f"Theorem {i}: For every positive integer n >= {i + 1}, the finite series sum of k from 1 to n equals n times (n + 1) divided by 2, verified by induction." * 2,
            origin="veyra-authored",
            source_url="https://github.com/eliosmernica15/veyra-labs",
            license="CC0-1.0",
            rights_verified=True,
            acquisition_method="local_authored",
            acquisition_date="2026-12-06",
            attribution="Veyra Labs",
            dataset_version="v1.0-math",
        )
        for i in range(6)
    ]

    entry_c, rep_c = registry.ingest_domain_corpus("code_v1", "code", docs_code, tok_path, tmp_path / "code_ds", context_length=32)
    entry_m, rep_m = registry.ingest_domain_corpus("math_v1", "mathematics", docs_math, tok_path, tmp_path / "math_ds", context_length=32)
    assert entry_c.document_count == 6 and entry_m.document_count == 6
    assert rep_c["contamination_check"]["exact_document_overlaps"] == 0

    mixed = registry.build_mixture_dataset({"code_v1": 0.6, "math_v1": 0.4}, split="train", seed=7)
    assert len(mixed["samples"]) >= 2
    assert mixed["tokenizer_sha256"] == tok_path.with_suffix(".meta.json").read_text(encoding="utf-8") or len(mixed["tokenizer_sha256"]) == 64
