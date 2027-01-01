#!/usr/bin/env python3
"""Native curriculum generator tests (WP69): correctness + decontamination."""
from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path

from scripts.gen_native_curriculum import build_curriculum

REPO = Path(__file__).resolve().parents[2]


def test_curriculum_sections_and_size():
    rows = build_curriculum()
    assert len(rows) >= 500
    sections = Counter(r["tags"][-1] for r in rows)
    for section in ("code", "math", "math-word", "3d-code", "fact", "json"):
        assert sections[section] >= 20, (section, sections)
    assert sections["3d-code"] >= 15


def test_curriculum_deterministic():
    a = [r["prompt"] for r in build_curriculum(7)]
    b = [r["prompt"] for r in build_curriculum(7)]
    assert a == b


def test_curriculum_code_compiles_and_runs():
    rows = build_curriculum()
    ns: dict = {}
    for row in rows:
        if row["tags"][-1] == "code":
            ast.parse(row["output"])  # raises on syntax error
            exec(row["output"], ns)  # noqa: S102 - our own generated snippets
    assert ns["add"](2, 3) == 5
    assert ns["square"](5) == 25
    assert ns["is_even"](4) is True
    assert ns["reverse_text"]("abc") == "cba"
    assert ns["factorial"](5) == 120
    assert ns["fibonacci"](10) == 55
    assert ns["is_prime"](17) is True
    assert ns["count_vowels"]("hello") == 2


def test_curriculum_has_no_sealed_overlap():
    rows = build_curriculum()
    ours = {" ".join(r["prompt"].split()).lower() for r in rows}
    held: set[str] = set()
    for path in (REPO / "tests" / "fixtures" / "soren_eval_tasks").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                held.add(" ".join(json.loads(line)["prompt"].split()).lower())
    assert not (ours & held)


def test_curriculum_math_answers_correct():
    rows = build_curriculum()
    checked = 0
    for row in rows:
        if row["tags"][-1] != "math":
            continue
        prompt = row["prompt"]
        if prompt.startswith("What is ") and "Reply with the number only" in prompt:
            expr = prompt[len("What is ") :].split("?")[0].strip()
            try:
                expected = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - test-local arithmetic
            except Exception:
                continue
            answer = row["output"].strip()
            try:
                got = float(answer.split("=")[-1].strip())
            except ValueError:
                continue
            assert got == expected, (prompt, answer, expected)
            checked += 1
    assert checked >= 50
