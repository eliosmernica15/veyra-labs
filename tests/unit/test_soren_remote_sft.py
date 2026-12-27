#!/usr/bin/env python3
"""Tests for the remote SFT stage (WP54)."""
from __future__ import annotations

import json

from scripts.free_remote_sft import final_answer, load_usable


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


def test_sft_workflow_yaml_and_separate_output():
    import yaml
    from pathlib import Path

    doc = yaml.safe_load(Path(".github/workflows/sft-soren.yml").read_text(encoding="utf-8"))
    text = Path(".github/workflows/sft-soren.yml").read_text(encoding="utf-8")
    assert "sft" in doc["jobs"]
    assert "soren-125m-sft-v0.1" in Path("scripts/free_remote_sft.py").read_text(encoding="utf-8")
    assert "secrets.HF_TOKEN" in text
