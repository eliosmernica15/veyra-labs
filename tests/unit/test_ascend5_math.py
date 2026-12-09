#!/usr/bin/env python3
"""ASCEND-5 §7: deterministic math routing — exact, verified, unseen operands."""
import pytest

from ml.tools.math_engine import MathEngine, MathError, safe_evaluate


def test_canonical_probes_exact():
    eng = MathEngine()
    assert eng.solve("What is 2 × 2?")["answer"] == "4"
    assert eng.solve("What is 12 × 13?")["answer"] == "156"
    assert eng.solve("What is 847 × 936?")["answer"] == "792792"
    assert eng.solve("What is 12345 × 6789?")["answer"] == "83810205"


def test_unseen_operands_and_verified_flag():
    eng = MathEngine()
    for a, b in [(17, 29), (999, 888), (123456, 789)]:
        result = eng.calculate(f"{a} * {b}")
        assert result["result"] == a * b
        assert result["verified"] is True
        assert result["result_exact_fraction"] == str(a * b)


def test_fractions_percent_division():
    eng = MathEngine()
    assert eng.solve("3/4 + 1/8")["result_exact_fraction"] == "7/8"
    assert eng.solve("What is 15% of 200?")["answer"] == "30"
    assert eng.solve("100 / 8")["result"] == 12.5
    assert eng.solve("What is 144 / 12?")["answer"] == "12"


def test_algebra_solutions_verified():
    eng = MathEngine()
    r = eng.solve("Solve 2x + 6 = 0")
    assert r["verified"] is True and r["solution"]["x"] == -3.0
    r = eng.solve("Solve 3x + 3 = 21 for x.")
    assert r["solution"]["x"] == 6.0 and r["verified"] is True
    r = eng.solve_quadratic(1, -5, 6)
    assert r["verified"] is True
    assert set(r["solution"]["roots"]) == {"3.0", "2.0"}


def test_safe_evaluator_rejects_dangerous_input():
    for bad in ["__import__('os').system('echo hi')", "open('/etc/passwd').read()",
                "1/0", "x + 1", "().__class__"]:
        with pytest.raises((MathError, Exception)):
            safe_evaluate(bad)


def test_statistics_probability_matrix():
    eng = MathEngine()
    stats = eng.statistics([1, 2, 3, 4])["result"]
    assert stats["mean"] == 2.5 and stats["median"] == 2.5
    assert eng.probability(3, 12)["result"] == 0.25
    m = eng.matrix_ops([[1, 2], [3, 4]])
    assert m["status"] == "success" and m["result"]["cols"] == 2


def test_symbolic_calculus_with_sympy():
    eng = MathEngine()
    try:
        d = eng.derivative("x**2 + 3*x")
    except MathError as exc:
        if "worker unavailable" in str(exc) or "No module named 'sympy'" in str(exc):
            pytest.skip("isolated SymPy runtime unavailable; symbolic computation failed closed")
        raise
    assert "2*x" in d["answer"].replace(" ", "")
    i = eng.integral("x", definite=(0, 1))
    assert i["status"] == "success"
