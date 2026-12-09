"""Independent, bounded checks for a subset of orchestrator outputs.

These checks validate arithmetic and basic mesh structure, not reasoning,
source truth, absence of mesh self-intersections, or formal proof.
"""
from __future__ import annotations

import ast
import math
import operator
from fractions import Fraction
from typing import Any, Dict


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def verify_fraction_result(result: Dict[str, Any]) -> Dict[str, Any]:
    expression = result.get("expression")
    if result.get("status") != "success" or result.get("operation") != "calculate":
        return {"status": "unverified", "verified": False, "reason": "not a successful calculator result"}
    if not isinstance(expression, str) or len(expression) > 1000:
        return {"status": "unverified", "verified": False, "reason": "no supported arithmetic expression"}
    try:
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError("expression too complex")
        def evaluate(node: ast.AST, depth: int = 0) -> Fraction:
            if depth > 24:
                raise ValueError("expression too deep")
            if isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
                if abs(node.value) > 1e100 or not math.isfinite(node.value):
                    raise ValueError("number out of range")
                literal = ast.get_source_segment(expression, node)
                value = Fraction(literal.replace("_", "")) if isinstance(node.value, float) and literal else Fraction(node.value)
                if abs(value.numerator) > 10**150 or value.denominator > 10**150:
                    raise ValueError("fraction out of range")
                return value
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                v = evaluate(node.operand, depth + 1)
                return v if isinstance(node.op, ast.UAdd) else -v
            if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
                v = _OPS[type(node.op)](evaluate(node.left, depth + 1), evaluate(node.right, depth + 1))
                if abs(v.numerator) > 10**150 or v.denominator > 10**150:
                    raise ValueError("fraction out of range")
                return Fraction(v)
            raise ValueError("unsupported verification expression")
        expected = evaluate(tree.body)
        actual = result.get("result")
        if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isfinite(actual):
            raise ValueError("numeric result unavailable")
        displayed = result.get("answer")
        if not isinstance(displayed, str):
            raise ValueError("displayed answer unavailable")
        if " (= " in displayed:
            fraction_text, decimal = displayed.split(" (= ", 1)
            if not decimal.endswith(")"):
                raise ValueError("invalid displayed fraction")
            shown = Fraction(fraction_text)
            approximation = float(decimal[:-1])
            display_matches = (shown == expected and math.isfinite(approximation) and
                               math.isclose(float(expected), approximation, rel_tol=1e-9, abs_tol=0.0))
        else:
            shown = Fraction(displayed)
            display_matches = shown == expected
        exact = result.get("result_exact_fraction")
        match = (math.isclose(float(expected), float(actual), rel_tol=1e-12, abs_tol=0.0) and display_matches)
        if exact is not None:
            match = match and Fraction(exact) == expected
        return {"status": "success" if match else "failed", "verified": match,
                "expected_fraction": str(expected), "method": "separate Fraction AST evaluator",
                "limitation": "displayed exact value checked; floating value compared with tolerance; not a formal proof"}
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
        return {"status": "unverified", "verified": False, "reason": str(exc)}


def verify_mesh_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute checks on the *submitted* triangles, not a recreated primitive.

    This deliberately does not call the creator's Mesh/validation methods.
    It checks edge incidence, opposite winding, degenerate triangles and signed
    volume; it is not an independent CAD kernel or a self-intersection test.
    """
    geometry, report = result.get("geometry"), result.get("report")
    if not isinstance(geometry, dict) or not isinstance(report, dict):
        return {"status": "unverified", "verified": False, "reason": "mesh geometry/report missing"}
    vertices, triangles = geometry.get("vertices"), geometry.get("triangles")
    if not isinstance(vertices, list) or not isinstance(triangles, list) or not 0 < len(vertices) <= 30000 or not 0 < len(triangles) <= 50000:
        return {"status": "unverified", "verified": False, "reason": "mesh size outside verification limits"}
    for v in vertices:
        if (not isinstance(v, (list, tuple)) or len(v) != 3 or
            any(isinstance(n, bool) or not isinstance(n, (int, float)) or
                abs(n) > 1e9 or not math.isfinite(n) for n in v)):
            return {"status": "unverified", "verified": False, "reason": "invalid vertex"}
    edges: Dict[tuple[int, int], list[int]] = {}
    signed_volume, degenerate = 0.0, 0
    for tri in triangles:
        if (not isinstance(tri, (list, tuple)) or len(tri) != 3 or
            any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(vertices) for i in tri)):
            return {"status": "unverified", "verified": False, "reason": "invalid face"}
        a, b, c = (vertices[i] for i in tri)
        u = [b[i] - a[i] for i in range(3)]
        v = [c[i] - a[i] for i in range(3)]
        normal = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
        if len(set(tri)) < 3 or math.sqrt(sum(n*n for n in normal)) < 2e-12:
            degenerate += 1
        signed_volume += (a[0]*normal[0] + a[1]*normal[1] + a[2]*normal[2]) / 6
        for start, end in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (min(start, end), max(start, end))
            edges.setdefault(key, []).append(1 if (start, end) == key else -1)
    checks = {"watertight_and_manifold_edges": all(len(directions) == 2 for directions in edges.values()),
              "opposite_edge_winding": all(len(ds) == 2 and sum(ds) == 0 for ds in edges.values()),
              "no_degenerate_triangles": degenerate == 0, "positive_signed_volume": signed_volume > 0}
    reported = report.get("volume")
    matches = (not isinstance(reported, bool) and isinstance(reported, (int, float)) and
               math.isfinite(reported) and report.get("triangles") == len(triangles) and
               math.isclose(reported, abs(signed_volume), rel_tol=1e-8, abs_tol=1e-9))
    verified = all(checks.values()) and matches
    return {"status": "success" if verified else "failed", "verified": verified,
            "checks": checks, "reported_volume_matches": matches,
            "signed_volume": signed_volume, "method": "separate triangle/edge computation on submitted geometry",
            "limitation": "basic topology and total signed volume only; no self-intersection or per-component orientation check"}
