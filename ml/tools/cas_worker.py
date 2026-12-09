"""Fixed isolated CAS worker. Run only through the namespace sandbox.

The input is JSON data, not Python code. AST nodes are translated through an
allowlist into SymPy objects; arbitrary Python/SymPy string evaluation is not
used. Isolation/time/resource limits are enforced by the caller.
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from typing import Any, Dict


class MathError(ValueError):
    pass


def _safe_symbolic_expression(expression: str, variable: str = "x"):
    """Construct SymPy nodes from a bounded AST; never sympify user strings.

    SymPy's string parser evaluates Python and is not safe for API input.
    Only elementary real expressions are supported. This limits syntax and
    complexity, but does not make general-purpose CAS operations a formal proof.
    """
    import sympy as sp
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", variable) or "__" in variable:
        raise MathError("invalid symbolic variable")
    expression = expression.strip().replace("^", "**")
    if not expression or len(expression) > 256:
        raise MathError("symbolic expression length must be 1..256")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise MathError("invalid symbolic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise MathError("symbolic expression too complex")
    symbols: Dict[str, Any] = {variable: sp.Symbol(variable)}
    functions = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp,
                 "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs}

    def build(node: ast.AST, depth: int = 0):
        if depth > 12:
            raise MathError("symbolic expression too deeply nested")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise MathError("only numeric literals are allowed")
            if abs(node.value) > 1e9 or not math.isfinite(node.value):
                raise MathError("symbolic number out of range")
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
        if isinstance(node, ast.Name):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,15}", node.id) or "__" in node.id:
                raise MathError("invalid symbolic name")
            if node.id in functions:
                raise MathError("function must be called")
            if node.id not in symbols:
                if len(symbols) >= 4:
                    raise MathError("too many symbolic variables")
                symbols[node.id] = sp.Symbol(node.id)
            return symbols[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = build(node.operand, depth + 1)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            left, right = build(node.left, depth + 1), build(node.right, depth + 1)
            if isinstance(node.op, ast.Pow):
                try:
                    exponent = float(right)
                except (TypeError, ValueError, OverflowError):
                    raise MathError("symbolic exponent must be a bounded real constant")
                if not right.is_number or not right.is_real or not math.isfinite(exponent) or abs(exponent) > 20:
                    raise MathError("symbolic exponents must be real constants between -20 and 20")
                if left.is_number:
                    try:
                        base = abs(float(left))
                        if not math.isfinite(base) or (base > 1 and exponent > 0 and math.log10(base) * exponent > 100):
                            raise MathError("symbolic power result out of range")
                    except (OverflowError, TypeError, ValueError) as exc:
                        raise MathError("symbolic power base out of range") from exc
                return left ** right
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if right == 0: raise MathError("division by zero")
            return left / right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in functions:
            if node.keywords or len(node.args) != 1:
                raise MathError("symbolic functions take one argument")
            return functions[node.func.id](build(node.args[0], depth + 1))
        raise MathError(f"unsupported symbolic syntax: {type(node).__name__}")

    return build(tree.body), symbols[variable]


def main():
    try:
        payload = json.loads(sys.stdin.read())
        import sympy as sp
        op = payload["operation"]
        expr, variable = _safe_symbolic_expression(payload["expression"], payload.get("variable", "x"))
        if op == "simplify":
            value = sp.simplify(expr)
        elif op == "derivative":
            value = sp.diff(expr, variable)
        elif op == "integral":
            bounds = payload.get("definite")
            value = sp.integrate(expr, variable if bounds is None else (variable, bounds[0], bounds[1]))
        else:
            raise MathError("unknown symbolic operation")
        answer = str(value)
        if op == "integral" and payload.get("definite") is not None and value.is_number:
            try:
                numeric = float(value)
                if math.isfinite(numeric):
                    answer = str(int(numeric)) if numeric == int(numeric) and abs(numeric) < 1e15 else f"{numeric:.10g}"
            except (ValueError, TypeError, OverflowError):
                pass
        unevaluated = bool(value.has(sp.Integral, sp.Derivative))
        result = {"status": "unverified" if unevaluated else "success", "operation": op,
                  "expression": payload["expression"], "result": str(value), "answer": answer,
                  "verified": None, "engine": f"sympy {sp.__version__}",
                  "verification": "CAS output; no independent formal proof performed" +
                                  ("; unevaluated expression remains" if unevaluated else ""),
                  "provenance": "tool-assisted (symbolic engine SymPy, isolated worker)"}
    except Exception as exc:
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
