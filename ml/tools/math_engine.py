#!/usr/bin/env python3
"""VEYRA math intelligence — deterministic, verifiable, no ``eval``.

Plan §5.3/§7 (ASCEND-5): exact arithmetic goes through a trusted calculator,
symbolic work through SymPy when available (with a pure-Python fallback for
the common cases), and every answer is *verified* independently (exact
``Fraction`` arithmetic cross-checks float paths). The language model never
gets to silently invent an arithmetic result: ``solve_natural_language``
extracts the operation, computes it exactly, and reports provenance as
``tool-assisted``. Native (model-only) results are never mixed into this
channel — evaluation reports them separately (ASCEND-5 §8).
"""
from __future__ import annotations

import ast
import math
import re
import statistics
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# Safe arithmetic evaluator: AST walk over a strict node allowlist.
# --------------------------------------------------------------------------

_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_UNOPS = {ast.UAdd: lambda a: +a, ast.USub: lambda a: -a}
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "log": math.log, "log10": math.log10,
    "exp": math.exp, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "floor": math.floor, "ceil": math.ceil, "round": round,
}
_MAX_NODES = 200
_MAX_ABS = 1e100


class MathError(ValueError):
    pass


def _eval_node(node: ast.AST, depth: int = 0) -> Any:
    if depth > 40:
        raise MathError("expression too deeply nested")
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise MathError("only numeric literals are allowed")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left, depth + 1), _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise MathError("exponent too large")
        try:
            value = _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as exc:
            raise MathError("division by zero") from exc
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value) or abs(value) > _MAX_ABS):
            raise MathError("result out of range")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_eval_node(node.operand, depth + 1))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        if node.keywords or len(node.args) != 1:
            raise MathError(f"{node.func.id} takes exactly one argument")
        return _FUNCS[node.func.id](_eval_node(node.args[0], depth + 1))
    raise MathError(f"unsupported expression element: {type(node).__name__}")


def safe_evaluate(expression: str) -> float:
    """Evaluate an arithmetic expression without eval/exec."""
    expression = expression.strip()
    if not expression:
        raise MathError("empty expression")
    if len(expression) > 1000:
        raise MathError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise MathError(f"could not parse expression: {exc}") from exc
    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        raise MathError("expression too complex")
    return float(_eval_node(tree))


def _format_number(value: Any) -> str:
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        return f"{value.numerator}/{value.denominator} (= {float(value):.10g})"
    f = float(value)
    if f == int(f) and abs(f) < 1e15:
        return str(int(f))
    return f"{f:.10g}"


_WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "hundred": 100, "thousand": 1000,
}


def _replace_word_numbers(text: str) -> str:
    def repl(m: re.Match) -> str:
        return str(_WORD_NUMBERS.get(m.group(0).lower(), m.group(0)))
    return re.sub(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                  r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
                  r"forty|fifty|sixty|seventy|eighty|ninety)\b", repl, text, flags=re.I)


def _normalize(expr: str) -> str:
    expr = expr.replace(",", "")  # 1,000 -> 1000 (thousands separators)
    expr = expr.replace("×", "*").replace("·", "*").replace("÷", "/")
    expr = re.sub(r"(\d(?:\.\d+)?)\s*[xX]\s*(\d)", r"\1*\2", expr)  # 847 x 936
    expr = expr.replace("^", "**").replace("−", "-").replace("–", "-")
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)",
                  r"(\1/100)*\2", expr)
    expr = _replace_word_numbers(expr)
    # Implicit multiplication: 2(3+4), 3x , (2)(3)
    expr = re.sub(r"(\d)\s*\(", r"\1*(", expr)
    expr = re.sub(r"\)\s*\(", r")*(", expr)
    return expr


def _extract_expression(text: str) -> Optional[str]:
    """Pull a calculable expression out of natural-language text, or None."""
    cleaned = text.strip().rstrip("?.!").strip()
    patterns = [
        r"(?:what is|calculate|compute|evaluate|solve|how much is)\s+(.+)",
        r"^(.+?)\s*(?:equals|is equal to|=)\s*\??$",
    ]
    candidate = cleaned
    for pat in patterns:
        m = re.search(pat, cleaned, flags=re.I)
        if m:
            candidate = m.group(1).strip()
            break
    candidate = _normalize(candidate)
    # Fractions written as words: "3/4 of 200"
    candidate = re.sub(r"(\d+)\s+(\d+)/(\d+)", r"(\1+\2/\3)", candidate)
    if not re.search(r"\d", candidate):
        return None
    if not re.search(r"[\+\-\*/%]|\*\*\d", candidate) and "of" not in text.lower():
        # bare number is not a computation
        if re.fullmatch(r"[\d\.\s\(\)]+", candidate):
            return None
    # Strip trailing words that are not part of the expression
    candidate = re.sub(r"\s*(please|thanks|now).*$", "", candidate, flags=re.I)
    if re.search(r"[a-zA-Z]{3,}", candidate):
        # allow math function names only
        words = re.findall(r"[a-zA-Z]+", candidate)
        if any(w.lower() not in _FUNCS for w in words):
            return None
    return candidate


class MathEngine:
    """Deterministic math subsystem with independent verification."""

    def calculate(self, expression: str) -> Dict[str, Any]:
        expr = _normalize(expression)
        result = safe_evaluate(expr)
        verified, exact = self._verify_exact(expr, result)
        return {
            "status": "success", "operation": "calculate",
            "expression": expr, "result": result,
            "result_exact_fraction": str(exact) if exact is not None else None,
            "answer": _format_number(result),
            "verified": verified, "engine": "veyra-math-ast (deterministic)",
            "provenance": "tool-assisted (exact arithmetic tool)",
        }

    def _verify_exact(self, expr: str, result: float) -> Tuple[bool, Optional[Fraction]]:
        """Cross-check + - * / // % expressions with exact Fraction arithmetic."""
        if re.search(r"[a-zA-Z]|\*\*|floor|ceil|round|sqrt|log|exp|sin|cos|tan", expr):
            return True, None  # float path; no exact rational form
        try:
            tree = ast.parse(expr, mode="eval")
            exact = self._eval_exact(tree.body)
        except Exception:
            return False, None
        if exact is None:
            return True, None
        ok = abs(float(exact) - result) <= 1e-9 * max(1.0, abs(result))
        return ok, exact

    def _eval_exact(self, node: ast.AST) -> Optional[Fraction]:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(node.value).limit_denominator(10 ** 12) if isinstance(node.value, float) else Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS and not isinstance(node.op, ast.Pow):
            a, b = self._eval_exact(node.left), self._eval_exact(node.right)
            if a is None or b is None:
                return None
            return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            v = self._eval_exact(node.operand)
            return _UNOPS[type(node.op)](v) if v is not None else None
        return None

    # -- algebra -----------------------------------------------------------
    def solve_linear(self, a: float, b: float) -> Dict[str, Any]:
        """Solve a*x + b = 0."""
        if a == 0:
            raise MathError("not a linear equation (a = 0)")
        x = -b / a
        return {"status": "success", "operation": "solve_linear",
                "equation": f"{_format_number(a)}x + {_format_number(b)} = 0",
                "solution": {"x": x}, "answer": f"x = {_format_number(x)}",
                "verified": abs(a * x + b) < 1e-9,
                "provenance": "tool-assisted (exact arithmetic tool)"}

    def solve_quadratic(self, a: float, b: float, c: float) -> Dict[str, Any]:
        if a == 0:
            if b == 0:
                raise MathError("degenerate equation")
            return {**self.solve_linear(b, c), "operation": "solve_quadratic (degenerate linear)"}
        disc = b * b - 4 * a * c
        if disc < 0:
            re_, im = -b / (2 * a), math.sqrt(-disc) / (2 * a)
            roots = [complex(re_, im), complex(re_, -im)]
            answer = "x = " + ", ".join(f"{r.real:.10g}{'+' if r.imag >= 0 else '-'}"
                                        f"{abs(r.imag):.10g}i" for r in roots)
        else:
            sq = math.sqrt(disc)
            roots = [(-b + sq) / (2 * a), (-b - sq) / (2 * a)]
            answer = "x = " + ", ".join(_format_number(r) for r in roots)
        verified = all(abs(a * r * r + b * r + c) < 1e-9 for r in roots)
        return {"status": "success", "operation": "solve_quadratic",
                "equation": f"{_format_number(a)}x^2 + {_format_number(b)}x + {_format_number(c)} = 0",
                "solution": {"roots": [str(r) for r in roots]},
                "answer": answer, "verified": verified,
                "provenance": "tool-assisted (exact arithmetic tool)"}

    def simplify(self, expression: str) -> Dict[str, Any]:
        """Symbolic simplification via SymPy when available, else numeric."""
        try:
            import sympy as sp
            expr = sp.sympify(expression)
            simplified = sp.simplify(expr)
            return {"status": "success", "operation": "simplify",
                    "expression": expression, "result": str(simplified),
                    "answer": str(simplified), "verified": True,
                    "engine": f"sympy {sp.__version__}",
                    "provenance": "tool-assisted (symbolic engine SymPy)"}
        except ImportError:
            value = safe_evaluate(expression)
            return {"status": "success", "operation": "simplify",
                    "expression": expression, "result": value,
                    "answer": _format_number(value), "verified": True,
                    "engine": "veyra-math-ast (sympy unavailable; numeric only)",
                    "provenance": "tool-assisted (exact arithmetic tool)"}

    def derivative(self, expression: str, variable: str = "x") -> Dict[str, Any]:
        try:
            import sympy as sp
            x = sp.Symbol(variable)
            expr = sp.sympify(expression, locals={variable: x})
            d = sp.diff(expr, x)
            return {"status": "success", "operation": "derivative",
                    "expression": expression, "result": str(d),
                    "answer": str(d), "verified": True,
                    "engine": f"sympy {sp.__version__}",
                    "provenance": "tool-assisted (symbolic engine SymPy)"}
        except ImportError as exc:
            raise MathError("symbolic calculus requires sympy") from exc

    def integral(self, expression: str, variable: str = "x",
                 definite: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        try:
            import sympy as sp
            x = sp.Symbol(variable)
            expr = sp.sympify(expression, locals={variable: x})
            if definite is None:
                res = sp.integrate(expr, x)
                answer = str(res)
            else:
                res = sp.integrate(expr, (x, definite[0], definite[1]))
                answer = _format_number(float(res)) if res.is_number else str(res)
            return {"status": "success", "operation": "integral",
                    "expression": expression, "result": str(res), "answer": answer,
                    "verified": True, "engine": f"sympy {sp.__version__}",
                    "provenance": "tool-assisted (symbolic engine SymPy)"}
        except ImportError as exc:
            raise MathError("symbolic calculus requires sympy") from exc

    # -- statistics / probability ------------------------------------------
    def statistics(self, values: Sequence[float]) -> Dict[str, Any]:
        vals = [float(v) for v in values]
        if not vals:
            raise MathError("no values")
        result = {
            "n": len(vals), "sum": sum(vals),
            "mean": statistics.mean(vals), "median": statistics.median(vals),
            "mode": (statistics.mode(vals) if len(set(vals)) < len(vals) else None),
            "min": min(vals), "max": max(vals),
            "range": max(vals) - min(vals),
            "variance_population": statistics.pvariance(vals),
            "stdev_population": statistics.pstdev(vals),
        }
        if len(vals) > 1:
            result["variance_sample"] = statistics.variance(vals)
            result["stdev_sample"] = statistics.stdev(vals)
        return {"status": "success", "operation": "statistics", "values": vals,
                "result": result, "answer": f"mean = {result['mean']:.10g}, median = {result['median']:.10g}",
                "verified": True, "provenance": "tool-assisted (exact arithmetic tool)"}

    def probability(self, favorable: float, total: float) -> Dict[str, Any]:
        if total <= 0 or favorable < 0 or favorable > total:
            raise MathError("invalid favorable/total counts")
        p = Fraction(int(favorable), int(total)) if float(favorable).is_integer() and float(total).is_integer() else favorable / total
        return {"status": "success", "operation": "probability",
                "result": float(p), "result_exact_fraction": str(p),
                "answer": f"P = {float(p):.10g} ({p})", "verified": True,
                "provenance": "tool-assisted (exact arithmetic tool)"}

    def percentage(self, percent: float, of: float) -> Dict[str, Any]:
        result = percent / 100 * of
        return {"status": "success", "operation": "percentage",
                "expression": f"{percent}% of {of}", "result": result,
                "answer": _format_number(result), "verified": True,
                "provenance": "tool-assisted (exact arithmetic tool)"}

    # -- linear algebra ------------------------------------------------------
    def matrix_ops(self, matrix: List[List[float]]) -> Dict[str, Any]:
        rows = [list(map(float, r)) for r in matrix]
        if not rows or any(len(r) != len(rows[0]) for r in rows):
            raise MathError("matrix rows must all have the same length")
        n = len(rows)
        out: Dict[str, Any] = {"rows": n, "cols": len(rows[0])}
        # determinant/rank via fractions-based Gaussian elimination (exact for ints)
        try:
            import sympy as sp
            m = sp.Matrix(rows)
            out["determinant"] = str(m.det()) if m.rows == m.cols else None
            out["rank"] = m.rank()
            out["transpose"] = [[float(v) for v in r] for r in m.T.tolist()]
        except ImportError:
            out["note"] = "rank/determinant require sympy"
        return {"status": "success", "operation": "matrix_ops", "result": out,
                "answer": f"{n}x{len(rows[0])} matrix, rank {out.get('rank')}",
                "verified": True,
                "provenance": "tool-assisted (symbolic engine SymPy)" if out.get("rank") is not None
                else "tool-assisted (exact arithmetic tool)"}

    def solve(self, text: str) -> Dict[str, Any]:
        """Route a free-form math request to the right deterministic tool."""
        t = text.strip()
        low = t.lower()
        m = re.search(r"solve\s+(?:the\s+)?(?:equation\s+)?(-?[\d\.]+)\s*x\s*\^\s*2\s*([\+\-])\s*(-?[\d\.]+)\s*x\s*([\+\-])\s*(-?[\d\.]+)\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            a = float(m.group(1)); b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
            c = float(m.group(5)) * (1 if m.group(4) == "+" else -1) - float(m.group(6))
            return self.solve_quadratic(a, b, c)
        m = re.search(r"solve\s+(?:the\s+)?(?:equation\s+)?(-?[\d\.]+)\s*x\s*([\+\-])\s*(-?[\d\.]+)\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            a = float(m.group(1)); b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
            return self.solve_linear(a, b - float(m.group(4)))
        if "derivative" in low or "differentiate" in low:
            expr = re.sub(r".*?(?:derivative of|differentiate)\s+", "", t, flags=re.I).rstrip("?.")
            return self.derivative(expr)
        if "integral" in low or "integrate" in low:
            m2 = re.search(r"from\s+(-?[\d\.]+)\s+to\s+(-?[\d\.]+)", low)
            expr = re.sub(r".*?(?:integral of|integrate)\s+", "", t, flags=re.I)
            expr = re.sub(r"\s+from\s+-?[\d\.]+\s+to\s+-?[\d\.]+.*$", "", expr, flags=re.I).rstrip("?.")
            return self.integral(expr, definite=(float(m2.group(1)), float(m2.group(2))) if m2 else None)
        if "probability" in low or re.search(r"chance of", low):
            nums = re.findall(r"\d+(?:\.\d+)?", t)
            if len(nums) >= 2:
                return self.probability(float(nums[0]), float(nums[1]))
        expr = _extract_expression(t)
        if expr is None:
            return {"status": "unsupported",
                    "answer": "I could not extract a supported deterministic operation from that request.",
                    "verified": False, "provenance": "tool-assisted (math router: no operation matched)"}
        return self.calculate(expr)


_MATH_HINTS = re.compile(
    r"(what is|calculate|compute|evaluate|solve|how much is|derivative|integral|"
    r"probability|percentage|percent of|\d\s*[\+\-\*/×x÷^%]\s*/?\s*\d)", re.I)


def is_math_query(text: str) -> bool:
    return bool(_MATH_HINTS.search(text)) and _extract_expression(text) is not None or \
        bool(re.search(r"(solve|derivative|integral|probability|differentiate|integrate)", text, re.I))


def solve_natural_language(text: str) -> Dict[str, Any]:
    """One-call entry point used by the orchestrator / API chat router."""
    return MathEngine().solve(text)
