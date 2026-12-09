#!/usr/bin/env python3
"""Reproducible benchmark system (ASCEND-5 §7/§8).

Non-negotiables implemented here:
- **native** (model-only) and **tool-assisted** results are always
  reported in separate channels — never blended into one score;
- repeated-generation consistency runs the *same* configuration N times
  (default 20) and reports exact-correctness, consistency and
  invalid-output rate per question;
- math cases are generated from unseen operands at runtime (seeded),
  never hardcoded benchmark answers;
- every run records checkpoint hash, tokenizer hash, seed, decoding
  settings, hardware and wall time (contamination-safe provenance);
- coding tasks execute in the CodeEngine sandbox and pass/fail on real
  test outcomes, not on plausibility.

Datasets are local/self-generated: no benchmark example from this file
may be used for training (contamination rule — see docs).
"""
from __future__ import annotations

import hashlib
import platform
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def _sha256(path: Optional[Path]) -> Optional[str]:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance_record(checkpoint_path: Optional[Path] = None,
                      tokenizer_path: Optional[Path] = None,
                      seed: Optional[int] = None,
                      config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from ml.hardware.inspector import detect_hardware
    return {"checkpoint_sha256": _sha256(checkpoint_path),
            "tokenizer_sha256": _sha256(tokenizer_path),
            "seed": seed, "config": config or {},
            "python": platform.python_version(),
            "hardware": detect_hardware()["summary"],
            "recorded_at": time.time(),
            "note": "native and tool-assisted channels are reported separately"}


# ---------------------------------------------------------------------------
def generate_math_cases(seed: int = 12345, n_per_op: int = 3) -> List[Dict[str, Any]]:
    """Unseen-operand arithmetic cases (deterministic under ``seed``)."""
    rng = random.Random(seed)
    cases: List[Dict[str, Any]] = []
    for _ in range(n_per_op):
        a, b = rng.randint(2, 99), rng.randint(2, 99)
        cases.append({"prompt": f"What is {a} × {b}?", "expected": str(a * b), "op": "multiply_2digit"})
    for _ in range(n_per_op):
        a, b = rng.randint(100, 999), rng.randint(100, 999)
        cases.append({"prompt": f"What is {a} × {b}?", "expected": str(a * b), "op": "multiply_3digit"})
    for _ in range(n_per_op):
        a, b = rng.randint(10000, 99999), rng.randint(1000, 9999)
        cases.append({"prompt": f"Calculate {a} × {b}.", "expected": str(a * b), "op": "multiply_big"})
    for _ in range(n_per_op):
        b = rng.randint(3, 99)
        a = b * rng.randint(3, 99)
        cases.append({"prompt": f"What is {a} ÷ {b}?", "expected": str(a // b), "op": "divide_exact"})
    for _ in range(n_per_op):
        p = rng.choice([10, 15, 20, 25, 40, 50, 75])
        of = rng.randint(40, 900)
        cases.append({"prompt": f"What is {p}% of {of}?", "expected": str(p * of // 100) if (p * of) % 100 == 0 else str(p * of / 100), "op": "percent"})
    for _ in range(n_per_op):
        a = rng.randint(2, 12); x = rng.randint(2, 20); c = rng.randint(1, 50)
        ans = (c - x) / a
        exp = str(int(ans)) if ans == int(ans) else str(ans)
        cases.append({"prompt": f"Solve {a}x + {x} = {c} for x.", "expected": exp, "op": "linear_equation"})
    # fixed canonical probes from ASCEND-5 §7 (also covered by unseen cases)
    cases += [
        {"prompt": "What is 2 × 2?", "expected": "4", "op": "canonical"},
        {"prompt": "What is 12 × 13?", "expected": "156", "op": "canonical"},
    ]
    return cases


def _extract_number(text: str) -> Optional[str]:
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return nums[-1] if nums else None


def evaluate_math_tool_assisted(seed: int = 12345) -> Dict[str, Any]:
    from ml.tools.math_engine import MathEngine
    engine = MathEngine()
    cases = generate_math_cases(seed=seed)
    rows = []
    for case in cases:
        prompt = case["prompt"]
        # word problems route through the same NL solver as production
        result = engine.solve(prompt) if "Solve" in prompt else engine.solve(prompt)
        got = _extract_number(result.get("answer", ""))
        ok = got is not None and abs(float(got) - float(case["expected"])) < 1e-9 and result.get("verified") is True
        rows.append({**case, "got": got, "correct": bool(ok), "verified_flag": result.get("verified")})
    by_op: Dict[str, Dict[str, int]] = {}
    for r in rows:
        slot = by_op.setdefault(r["op"], {"n": 0, "correct": 0})
        slot["n"] += 1; slot["correct"] += int(r["correct"])
    return {"channel": "tool-assisted", "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "accuracy": (sum(r["correct"] for r in rows) / len(rows)) if rows else 0.0,
            "by_op": by_op, "rows": rows, "seed": seed}


def consistency_suite(generate_fn: Callable[[str], str], cases: List[Dict[str, Any]],
                      repeats: int = 20) -> Dict[str, Any]:
    """Run each question ``repeats`` times under one fixed configuration."""
    per_question = []
    for case in cases:
        answers = [generate_fn(case["prompt"]) for _ in range(repeats)]
        extracted = [_extract_number(a) for a in answers]
        def _is_correct(got: Optional[str]) -> bool:
            if got is None:
                return False
            try:
                return abs(float(got) - float(case["expected"])) < 1e-9
            except ValueError:
                return False
        correct = sum(_is_correct(g) for g in extracted)
        modal = max(set(extracted), key=extracted.count) if extracted else None
        consistent = sum(1 for g in extracted if g == modal)
        per_question.append({
            "prompt": case["prompt"], "expected": case["expected"], "op": case.get("op"),
            "repeats": repeats, "correct": correct,
            "exact_correctness": correct / repeats if repeats else 0.0,
            "consistency": consistent / repeats if repeats else 0.0,
            "invalid_output_rate": sum(1 for g in extracted if g is None) / repeats if repeats else 0.0,
            "sample_answers": answers[:3],
        })
    n = len(per_question)
    return {"repeats": repeats, "questions": n,
            "mean_exact_correctness": sum(q["exact_correctness"] for q in per_question) / n if n else 0.0,
            "mean_consistency": sum(q["consistency"] for q in per_question) / n if n else 0.0,
            "mean_invalid_rate": sum(q["invalid_output_rate"] for q in per_question) / n if n else 0.0,
            "per_question": per_question}


def evaluate_math_native(generate_fn: Callable[[str], str], seed: int = 999,
                         repeats: int = 20) -> Dict[str, Any]:
    cases = generate_math_cases(seed=seed)[:6]
    suite = consistency_suite(generate_fn, cases, repeats=repeats)
    return {"channel": "native (model-only, no tools)", **suite}


# ---------------------------------------------------------------------------
CODING_TASKS: List[Dict[str, Any]] = [
    {"id": "add", "prompt": "Write a function add(a, b) that returns a + b.",
     "tests": "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"},
    {"id": "is_even", "prompt": "Write a function is_even(n) returning True iff n is even.",
     "tests": "assert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True\n"},
    {"id": "reverse_string", "prompt": "Write a function reverse_string(s) that reverses s.",
     "tests": "assert reverse_string('abc') == 'cba'\nassert reverse_string('') == ''\n"},
    {"id": "max_of_list", "prompt": "Write a function max_of_list(xs) returning the maximum.",
     "tests": "assert max_of_list([1, 9, 3]) == 9\nassert max_of_list([-5, -1]) == -1\n"},
    {"id": "factorial", "prompt": "Write a function factorial(n) computing n!.",
     "tests": "assert factorial(0) == 1\nassert factorial(5) == 120\n"},
]


def evaluate_code_solutions(solutions: Dict[str, str]) -> Dict[str, Any]:
    """Score candidate solutions (id -> code) by sandboxed test execution."""
    from ml.tools.code_engine import CodeEngine
    engine = CodeEngine()
    rows = []
    for task in CODING_TASKS:
        code = solutions.get(task["id"], "")
        if not code:
            rows.append({"id": task["id"], "status": "missing", "passed": False})
            continue
        result = engine.evaluate_code(code, test_code=task["tests"])
        passed = result["status"] == "completed" and result.get("test_pass") is not False
        rows.append({"id": task["id"], "status": result["status"], "passed": bool(passed),
                     "stderr": result["stderr"][:300]})
    passed_n = sum(r["passed"] for r in rows)
    return {"channel": "tool-assisted (sandboxed execution)", "n": len(rows),
            "passed": passed_n, "pass_rate": passed_n / len(rows) if rows else 0.0, "rows": rows}


# ---------------------------------------------------------------------------
LOGIC_CASES = [
    {"prompt": "All cats are animals. Some pets are cats. Must some pets be animals?", "expected": "yes"},
    {"prompt": "If 3 people can paint a fence in 6 days, how many days for 6 people at the same rate?", "expected": "3"},
    {"prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?", "expected": "5"},
]


def evaluate_reasoning(generate_fn: Callable[[str], str]) -> Dict[str, Any]:
    rows = []
    for case in LOGIC_CASES:
        out = generate_fn(case["prompt"])
        rows.append({"prompt": case["prompt"], "expected": case["expected"],
                     "output_sample": out[:200], "contains_expected": case["expected"].lower() in out.lower()})
    return {"channel": "native (as provided)", "n": len(rows),
            "hits": sum(r["contains_expected"] for r in rows), "rows": rows}
