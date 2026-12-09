#!/usr/bin/env python3
"""ASCEND-5 §7/§8: benchmark honesty — channels separate, tool channel exact,
consistency measured over repeated generations."""
import pytest

from ml.evaluation.benchmarks import (
    CODING_TASKS, consistency_suite, evaluate_code_solutions, evaluate_math_tool_assisted,
    generate_math_cases,
)
from ml.tools.math_engine import MathEngine


def test_math_cases_are_unseen_and_seeded():
    a = generate_math_cases(seed=7)
    b = generate_math_cases(seed=7)
    assert a == b  # reproducible
    assert len(a) >= 20


def test_tool_assisted_math_is_exact():
    result = evaluate_math_tool_assisted(seed=12345)
    assert result["channel"] == "tool-assisted"
    assert result["accuracy"] == 1.0
    assert result["correct"] == result["n"]


def test_consistency_suite_measures_repeats():
    engine = MathEngine()
    cases = [{"prompt": "What is 3 * 7?", "expected": "21"}]
    suite = consistency_suite(lambda p: engine.solve(p)["answer"], cases, repeats=20)
    q = suite["per_question"][0]
    assert q["exact_correctness"] == 1.0 and q["consistency"] == 1.0


def test_consistency_suite_catches_flaky_generator():
    state = {"n": 0}
    def flaky(_prompt):
        state["n"] += 1
        return "4" if state["n"] % 2 == 0 else "5"
    suite = consistency_suite(flaky, [{"prompt": "2*2?", "expected": "4"}], repeats=20)
    q = suite["per_question"][0]
    assert q["exact_correctness"] == 0.5
    assert q["consistency"] == 0.5


def test_coding_eval_executes_real_tests():
    good = {
        "add": "def add(a,b):\n    return a+b\n",
        "is_even": "def is_even(n):\n    return n % 2 == 0\n",
        "reverse_string": "def reverse_string(s):\n    return s[::-1]\n",
        "max_of_list": "def max_of_list(xs):\n    return max(xs)\n",
        "factorial": "def factorial(n):\n    import math\n    return math.factorial(n)\n",
    }
    from ml.tools.code_engine import run_python_sandboxed
    probe = run_python_sandboxed("print('ok')")
    if probe["status"] == "unavailable":
        pytest.skip("kernel namespace isolation is unavailable; execution correctly failed closed")
    result = evaluate_code_solutions(good)
    assert result["pass_rate"] == 1.0
    empty = evaluate_code_solutions({})
    assert empty["pass_rate"] == 0.0  # missing solutions fail honestly
    assert {t["id"] for t in CODING_TASKS} == set(good)
