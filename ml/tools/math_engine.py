#!/usr/bin/env python3
"""Veyra's bounded, deterministic math tools; no Python eval of input.

Supported arithmetic expressions receive an independent Fraction cross-check.
Symbolic calculus runs in an isolated SymPy worker when available; floating
point, matrix and symbolic answers are explicitly marked unverified unless a
separate check was actually performed. Native model results remain separate.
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
        if abs(node.value) > _MAX_ABS or not math.isfinite(node.value):
            raise MathError("number out of range")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval_node(node.left, depth + 1), _eval_node(node.right, depth + 1)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise MathError("exponent too large")
            if abs(left) > 1 and right > 0 and math.log10(abs(left)) * right > 100:
                raise MathError("power result out of range")
        try:
            value = _BINOPS[type(node.op)](left, right)
        except (ZeroDivisionError, OverflowError, ValueError) as exc:
            raise MathError(f"invalid arithmetic: {exc}") from exc
        if not isinstance(value, (int, float)) or abs(value) > _MAX_ABS or not math.isfinite(value):
            raise MathError("result out of range or non-real")
        return value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
        return _UNOPS[type(node.op)](_eval_node(node.operand, depth + 1))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        if node.keywords or len(node.args) != 1:
            raise MathError(f"{node.func.id} takes exactly one argument")
        try:
            value = _FUNCS[node.func.id](_eval_node(node.args[0], depth + 1))
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise MathError(f"invalid function argument: {exc}") from exc
        if not isinstance(value, (int, float)) or abs(value) > _MAX_ABS or not math.isfinite(value):
            raise MathError("function result out of range")
        return value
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
    # Word operators: "45 divided by 9", "6 times 7", "half of 84".
    expr = re.sub(r"\bdivided\s+by\b", "/", expr, flags=re.I)
    expr = re.sub(r"\bmultiplied\s+by\b", "*", expr, flags=re.I)
    expr = re.sub(r"\btimes\b", "*", expr, flags=re.I)
    expr = re.sub(r"\bplus\b", "+", expr, flags=re.I)
    expr = re.sub(r"\bminus\b", "-", expr, flags=re.I)
    expr = re.sub(r"\b(?:a|an)?\s*half\s+of\s+(-?[\d.]+)", r"((\1)/2)", expr, flags=re.I)
    expr = re.sub(r"\b(?:a|an)?\s*quarter\s+of\s+(-?[\d.]+)", r"((\1)/4)", expr, flags=re.I)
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
    # Strip trailing answer-format directives ("Reply with the number only.",
    # "Show your working.", "Answer only.") so they cannot poison extraction:
    # without this, "What is 17 + 25? Reply with the number only." was
    # unsupported even though the arithmetic itself is trivially calculable.
    candidate = re.sub(
        r"\s*(?:reply|respond|answer)\b[^0-9]*$",
        "",
        candidate,
        flags=re.I,
    ).strip()
    candidate = re.sub(
        r"\s*(?:show your working|number only|answer only|just the number)\.?$",
        "",
        candidate,
        flags=re.I,
    ).strip()
    candidate = candidate.rstrip("?.!").strip()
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
            "answer": _format_number(exact if exact is not None else result),
            "verified": verified, "engine": "veyra-math-ast (deterministic)",
            "verification": ("rational and floating calculations compared with relative tolerance; the numeric field may be rounded"
                             if exact is not None else "no independent rational cross-check"),
            "provenance": "tool-assisted (Fraction cross-check)" if exact is not None else
                          "tool-assisted (floating-point computation; not independently verified)",
        }

    def _verify_exact(self, expr: str, result: float) -> Tuple[Optional[bool], Optional[Fraction]]:
        """Cross-check bounded + - * / // % expressions with rational arithmetic."""
        try:
            tree = ast.parse(expr, mode="eval")
            exact = self._eval_exact(tree.body, expr)
        except (ValueError, OverflowError, ZeroDivisionError):
            return False, None
        if exact is None:
            return None, None
        expected = float(exact)
        # A nonzero rational that underflows to zero cannot validate a zero
        # floating-point result. Do not use an absolute tolerance around zero.
        ok = not (exact != 0 and expected == 0) and math.isclose(expected, result, rel_tol=1e-12, abs_tol=0.0)
        return ok, exact

    def _eval_exact(self, node: ast.AST, source: str) -> Optional[Fraction]:
        def bounded(value: Any) -> Optional[Fraction]:
            value = Fraction(value)
            return value if max(value.numerator.bit_length(), value.denominator.bit_length()) <= 4096 else None
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
            if isinstance(node.value, int):
                return bounded(node.value)
            # Preserve the user's decimal literal rather than the rounded AST
            # float representation. Exponential notation is accepted too.
            literal = ast.get_source_segment(source, node)
            return bounded(Fraction(literal.replace("_", ""))) if literal else bounded(Fraction(str(node.value)))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS and not isinstance(node.op, ast.Pow):
            a, b = self._eval_exact(node.left, source), self._eval_exact(node.right, source)
            if a is None or b is None:
                return None
            return bounded(_BINOPS[type(node.op)](a, b))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNOPS:
            v = self._eval_exact(node.operand, source)
            return bounded(_UNOPS[type(node.op)](v)) if v is not None else None
        return None

    # -- algebra -----------------------------------------------------------
    @staticmethod
    def _validate_algebra_coefficients(*values: float) -> None:
        # Bounds keep products, square roots and substitution residuals finite.
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
               abs(v) > 1e50 or not math.isfinite(v) or 0 < abs(v) < 1e-50 for v in values):
            raise MathError("algebra coefficients must be finite, between 1e-50 and 1e50 in magnitude, or zero")

    def solve_linear(self, a: float, b: float) -> Dict[str, Any]:
        """Solve a*x + b = 0."""
        self._validate_algebra_coefficients(a, b)
        if a == 0:
            raise MathError("not a linear equation (a = 0)")
        x = -b / a
        return {"status": "success", "operation": "solve_linear",
                "equation": f"{_format_number(a)}x + {_format_number(b)} = 0",
                "solution": {"x": x}, "answer": f"x = {_format_number(x)}",
                "verified": abs(a * x + b) < 1e-9,
                "verification": "floating-point substitution residual below 1e-9; not a formal proof",
                "provenance": "tool-assisted (floating-point algebra with residual check)"}

    def solve_quadratic(self, a: float, b: float, c: float) -> Dict[str, Any]:
        self._validate_algebra_coefficients(a, b, c)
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
                "verification": "floating-point substitution residual below 1e-9; not a formal proof",
                "provenance": "tool-assisted (floating-point algebra with residual check)"}

    def _symbolic(self, operation: str, expression: str, variable: str = "x",
                  definite: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """Run bounded AST-to-SymPy work under the fail-closed sandbox."""
        import json
        from pathlib import Path
        from ml.tools.sandbox import run_isolated_python
        if not isinstance(expression, str) or not 0 < len(expression) <= 256:
            raise MathError("symbolic expression length must be 1..256")
        if not isinstance(variable, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", variable) or "__" in variable:
            raise MathError("invalid symbolic variable")
        if definite is not None and (not isinstance(definite, (tuple, list)) or len(definite) != 2 or
                                     any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                                         abs(v) > 1e9 or not math.isfinite(v) for v in definite)):
            raise MathError("symbolic integration bounds must be finite numeric pairs")
        payload = json.dumps({"operation": operation, "expression": expression, "variable": variable,
                              "definite": definite}, allow_nan=False)
        worker = Path(__file__).with_name("cas_worker.py").read_text(encoding="utf-8")
        run = run_isolated_python(worker, timeout_seconds=8, max_output_chars=20_000, stdin_text=payload)
        if run["status"] != "completed" or run.get("output_truncated"):
            raise MathError("symbolic worker unavailable or exceeded its resource limit: " + run["status"])
        try:
            result = json.loads(run["stdout"])
        except (TypeError, ValueError) as exc:
            raise MathError("symbolic worker returned invalid output") from exc
        if result.get("status") == "error":
            raise MathError(str(result.get("error", "symbolic operation failed"))[:500])
        return result

    def simplify(self, expression: str) -> Dict[str, Any]:
        return self._symbolic("simplify", expression)

    def derivative(self, expression: str, variable: str = "x") -> Dict[str, Any]:
        return self._symbolic("derivative", expression, variable)

    def integral(self, expression: str, variable: str = "x",
                 definite: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        return self._symbolic("integral", expression, variable, definite)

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
                "verified": None, "provenance": "tool-assisted (floating-point statistics; not independently verified)"}

    def probability(self, favorable: float, total: float) -> Dict[str, Any]:
        if (isinstance(favorable, bool) or isinstance(total, bool) or
            not isinstance(favorable, (int, float)) or not isinstance(total, (int, float)) or
            abs(favorable) > 1e100 or abs(total) > 1e100 or
            not math.isfinite(favorable) or not math.isfinite(total) or
            total <= 0 or favorable < 0 or favorable > total):
            raise MathError("invalid favorable/total counts")
        integral_counts = float(favorable).is_integer() and float(total).is_integer()
        p = Fraction(int(favorable), int(total)) if integral_counts else favorable / total
        verified = math.isclose(float(p), float(favorable) / float(total), rel_tol=1e-12, abs_tol=0.0) if integral_counts else None
        return {"status": "success", "operation": "probability",
                "result": float(p), "result_exact_fraction": str(p) if integral_counts else None,
                "answer": f"P = {float(p):.10g} ({p})", "verified": verified,
                "provenance": "tool-assisted (Fraction cross-check)" if integral_counts else
                              "tool-assisted (floating-point computation; not independently verified)"}

    def percentage(self, percent: float, of: float) -> Dict[str, Any]:
        result = percent / 100 * of
        return {"status": "success", "operation": "percentage",
                "expression": f"{percent}% of {of}", "result": result,
                "answer": _format_number(result), "verified": None,
                "provenance": "tool-assisted (floating-point percentage; not independently verified)"}

    # -- linear algebra ------------------------------------------------------
    def matrix_ops(self, matrix: List[List[float]]) -> Dict[str, Any]:
        """Bounded rational Gaussian elimination; no host-side SymPy execution.

        Float inputs use their decimal string representation. Rank and
        determinant are computed exactly for those represented values, but
        are not independently checked and are not condition-number estimates.
        """
        if not isinstance(matrix, (list, tuple)) or not 1 <= len(matrix) <= 16:
            raise MathError("matrix must have 1..16 rows")
        if (any(not isinstance(row, (list, tuple)) for row in matrix) or
                not 1 <= len(matrix[0]) <= 16 or any(len(row) != len(matrix[0]) for row in matrix)):
            raise MathError("matrix must have 1..16 equal-length columns")
        for row in matrix:
            for value in row:
                if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                        abs(value) > 1e9 or not math.isfinite(value) or 0 < abs(value) < 1e-12):
                    raise MathError("matrix entries must be finite numbers between 1e-12 and 1e9 in magnitude, or zero")
        nrows, ncols = len(matrix), len(matrix[0])
        rows = [[Fraction(str(v)) for v in row] for row in matrix]
        rank, det = 0, Fraction(1)
        for col in range(ncols):
            pivot = next((i for i in range(rank, nrows) if rows[i][col]), None)
            if pivot is None:
                continue
            if pivot != rank:
                rows[pivot], rows[rank] = rows[rank], rows[pivot]
                det = -det
            value = rows[rank][col]
            det *= value
            for row in range(rank + 1, nrows):
                if rows[row][col]:
                    factor = rows[row][col] / value
                    for k in range(col + 1, ncols):
                        rows[row][k] -= factor * rows[rank][k]
                    rows[row][col] = Fraction(0)
            rank += 1
            if rank == nrows:
                break
        determinant = None if nrows != ncols else str(det if rank == nrows else Fraction(0))
        out = {"rows": nrows, "cols": ncols, "rank": rank, "determinant": determinant,
               "transpose": [[float(matrix[i][j]) for i in range(nrows)] for j in range(ncols)]}
        return {"status": "success", "operation": "matrix_ops", "result": out,
                "answer": f"{nrows}x{ncols} matrix, rank {rank}", "verified": None,
                "provenance": "tool-assisted (bounded rational elimination; not independently verified)"}

    def solve(self, text: str) -> Dict[str, Any]:
        """Route a free-form math request to the right deterministic tool."""
        t = text.strip()
        low = t.lower()
        m = re.search(r"solve\s+(?:for\s+x\s*[:\-]?\s*)?(?:the\s+)?(?:equation\s+)?(-?[\d\.]+)\s*x\s*\^\s*2\s*([\+\-])\s*(-?[\d\.]+)\s*x\s*([\+\-])\s*(-?[\d\.]+)\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            a = float(m.group(1)); b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
            c = float(m.group(5)) * (1 if m.group(4) == "+" else -1) - float(m.group(6))
            return self.solve_quadratic(a, b, c)
        m = re.search(r"solve\s+(?:for\s+x\s*[:\-]?\s*)?(?:the\s+)?(?:equation\s+)?(-?[\d\.]+)\s*x\s*([\+\-])\s*(-?[\d\.]+)\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            a = float(m.group(1)); b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
            return self.solve_linear(a, b - float(m.group(4)))
        # Bare linear equations without a "solve" prefix (WP74 battery:
        # "3x + 7 = 22" reached the specialist and got x=2, wrong).
        m = re.search(r"(-?[\d\.]+)\s*\*?\s*x\s*([\+\-])\s*(-?[\d\.]+)\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            a = float(m.group(1)); b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
            return self.solve_linear(a, b - float(m.group(4)))
        m = re.search(r"(-?[\d\.]+)\s*\*?\s*x\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            return self.solve_linear(float(m.group(1)), -float(m.group(2)))
        m = re.search(r"\bx\s*([\+\-])\s*(-?[\d\.]+)\s*=\s*(-?[\d\.]+)", t, flags=re.I)
        if m:
            b = float(m.group(2)) * (1 if m.group(1) == "+" else -1)
            return self.solve_linear(1.0, b - float(m.group(3)))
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
