#!/usr/bin/env python3
"""Tests for the remote SFT stage (WP54)."""
from __future__ import annotations

import json

from scripts.free_remote_sft import (
    final_answer,
    format_gsm8k_rows,
    gsm8k_final_number,
    load_usable,
    normalize_prompt_text,
)


def test_final_answer_extracts_post_think_text():
    assert final_answer("<think>reasoning</think>\nThe answer.") == "The answer."
    assert final_answer("plain answer") == "plain answer"


def test_final_answer_rejects_truncated_think():
    assert final_answer("<think>still thinking") is None
    assert final_answer("<think>x</think>") is None
    assert final_answer("") is None


def test_load_usable_counts_only_complete_answers(tmp_path):
    path = tmp_path / "demo.jsonl"
    rows = [
        {"prompt": "hi?", "output": "<think>r</think> Hello there.", "teacher_model_id": "Qwen/Qwen3-0.6B",
         "teacher_revision": "abc", "license_review_ref": "ref", "prompt_sha256": "p", "output_sha256": "o"},
        {"prompt": "cut?", "output": "<think>never ends", "teacher_model_id": "Qwen/Qwen3-1.7B",
         "teacher_revision": "def", "license_review_ref": "ref", "prompt_sha256": "p2", "output_sha256": "o2"},
        {"prompt": "plain?", "output": "A complete plain answer.", "teacher_model_id": "Qwen/Qwen3-1.7B",
         "teacher_revision": "def", "license_review_ref": "ref", "prompt_sha256": "p3", "output_sha256": "o3"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    usable, stats = load_usable([path])
    assert stats["total"] == 3
    assert stats["usable"] == 2
    assert stats["truncated_think"] == 1
    assert usable[0]["answer"] == "Hello there."
    assert usable[1]["teacher_model_id"] == "Qwen/Qwen3-1.7B"


def test_load_usable_keeps_short_numeric_answers(tmp_path):
    """Regression (run 52122859302): bare-number GSM8K answers are usable."""
    path = tmp_path / "demo.jsonl"
    rows = [
        {"prompt": "How many apples?\nReply with the number only.", "output": "42",
         "teacher_model_id": "openai/gsm8k-train", "teacher_revision": "r",
         "license_review_ref": "ref", "prompt_sha256": "p", "output_sha256": "o"},
        {"prompt": "Tiny junk?", "output": "ok", "teacher_model_id": "Qwen/Qwen3-0.6B",
         "teacher_revision": "r", "license_review_ref": "ref",
         "prompt_sha256": "p2", "output_sha256": "o2"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    usable, stats = load_usable([path])
    assert stats["usable"] == 1
    assert stats["empty_answer"] == 1
    assert usable[0]["answer"] == "42"


def test_gsm8k_formatting_strips_annotations_and_extracts_number():
    answer = "He has 2<<2*3=6>> boxes.\n#### 42"
    assert gsm8k_final_number(answer) == "42"
    full = format_gsm8k_rows("How many?", answer, "full")
    assert len(full) == 1
    assert "<<" not in full[0]["output"]
    assert full[0]["output"].endswith("#### 42")
    only = format_gsm8k_rows("How many?", answer, "answer")
    assert only[0]["output"] == "42"
    assert only[0]["prompt"].endswith("Reply with the number only.")
    both = format_gsm8k_rows("How many?", answer, "both")
    assert len(both) == 2


def test_load_usable_excludes_eval_overlap(tmp_path):
    path = tmp_path / "demo.jsonl"
    rows = [
        {"prompt": "What is the capital of France? Reply with the city name only.",
         "output": "Paris.", "teacher_model_id": "T", "teacher_revision": "r",
         "license_review_ref": "ref", "prompt_sha256": "p", "output_sha256": "o"},
        {"prompt": "A different question entirely?", "output": "A fine answer.",
         "teacher_model_id": "T", "teacher_revision": "r",
         "license_review_ref": "ref", "prompt_sha256": "p2", "output_sha256": "o2"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    eval_prompts = {normalize_prompt_text(rows[0]["prompt"])}
    usable, stats = load_usable([path], eval_prompts=eval_prompts)
    assert stats["excluded_eval_overlap"] == 1
    assert stats["usable"] == 1
    assert usable[0]["prompt"] == rows[1]["prompt"]


def test_sft_workflow_yaml_and_separate_output():
    import yaml
    from pathlib import Path

    doc = yaml.safe_load(Path(".github/workflows/sft-soren.yml").read_text(encoding="utf-8"))
    text = Path(".github/workflows/sft-soren.yml").read_text(encoding="utf-8")
    assert "sft" in doc["jobs"]
    assert "soren-125m-sft-v0.1" in Path("scripts/free_remote_sft.py").read_text(encoding="utf-8")
    assert "secrets.HF_TOKEN" in text
