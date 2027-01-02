"""Bounded deterministic science tools, with explicit numerical limitations.

These methods are computations, not formal proofs. RK4 reports a step-doubling
estimate, and golden-section search assumes a unimodal objective. Formal
checker availability is reported separately; no checker is run implicitly.
"""
from __future__ import annotations

import math
import operator
import re
import shutil
from typing import Any, Dict, Optional, Sequence, Tuple


class ScienceError(ValueError):
    pass


def _finite(*values: float) -> None:
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or abs(x) > 1e12 or not math.isfinite(x) for x in values):
        raise ScienceError("values must be finite numbers with magnitude at most 1e12")


def _integer(value: int, minimum: int, maximum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ScienceError(f"{name} must be an integer between {minimum} and {maximum}")
    return value


def _ok(operation: str, answer: str, result: Any, verified: Optional[bool] = None, **extra: Any) -> Dict[str, Any]:
    out = {"status": "success", "operation": operation, "answer": answer,
           "result": result, "verified": verified,
           "provenance": "tool_verified" if verified is True else "tool_computed"}
    out.update(extra)
    return out


class ScienceEngine:
    def trig(self, func: str, degrees: float) -> Dict[str, Any]:
        _finite(degrees)
        if not isinstance(func, str):
            raise ScienceError("func must be sin, cos, or tan")
        func = func.lower()
        f = {"sin": math.sin, "cos": math.cos, "tan": math.tan}.get(func)
        if f is None:
            raise ScienceError("func must be sin, cos, or tan")
        angle = math.radians(degrees)
        if func == "tan" and abs(math.cos(angle)) < 1e-12:
            raise ScienceError("tangent is undefined at this angle")
        value = f(angle)
        return _ok("trig", f"{func}({degrees}°) = {value:.10g}", value,
                   radians=angle, verification="floating-point result; not an independent proof")

    def triangle_area(self, base: float, height: float) -> Dict[str, Any]:
        _finite(base, height)
        if base < 0 or height < 0:
            raise ScienceError("dimensions must be non-negative")
        value = base * height / 2
        return _ok("triangle_area", f"A = {value:.10g}", value)

    def circle(self, radius: float) -> Dict[str, Any]:
        _finite(radius)
        if radius < 0:
            raise ScienceError("radius must be non-negative")
        area, circumference = math.pi * radius ** 2, 2 * math.pi * radius
        return _ok("circle", f"area = {area:.10g}, circumference = {circumference:.10g}",
                   {"area": area, "circumference": circumference})

    def distance_2d(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> Dict[str, Any]:
        if not isinstance(p1, (tuple, list)) or not isinstance(p2, (tuple, list)) or len(p1) != 2 or len(p2) != 2:
            raise ScienceError("points must be two numeric coordinates each")
        _finite(*p1, *p2)
        d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        return _ok("distance_2d", f"d = {d:.10g}", d)

    def pythagorean(self, a: float, b: Optional[float] = None, c: Optional[float] = None) -> Dict[str, Any]:
        _finite(a, *(x for x in (b, c) if x is not None))
        if a < 0 or (b is not None and b < 0) or (c is not None and c < 0):
            raise ScienceError("lengths must be non-negative")
        if b is not None and c is None:
            hyp = math.hypot(a, b)
            return _ok("pythagorean", f"c = {hyp:.10g}", hyp,
                       verified=math.isclose(hyp * hyp, a * a + b * b, rel_tol=1e-12, abs_tol=1e-12),
                       verification="substituted back into Pythagorean identity")
        if c is not None and b is None:
            if c < a:
                raise ScienceError("hypotenuse must be at least the leg")
            leg = math.sqrt(c * c - a * a)
            return _ok("pythagorean", f"b = {leg:.10g}", leg,
                       verified=math.isclose(a * a + leg * leg, c * c, rel_tol=1e-12, abs_tol=1e-12),
                       verification="substituted back into Pythagorean identity")
        raise ScienceError("provide (a, b) for hypotenuse or (a, c=...) for a leg")

    def number_theory(self, n: int) -> Dict[str, Any]:
        _integer(n, 1, 10**12, "n")
        factors = []
        m, d = n, 2
        while d * d <= m:
            while m % d == 0:
                factors.append(d)
                m //= d
            d += 1 if d == 2 else 2
        if m > 1:
            factors.append(m)
        fib = [0, 1]
        while fib[-1] <= n:
            fib.append(fib[-1] + fib[-2])
        verified = math.prod(factors) == n and all(_is_prime(p) for p in factors)
        return _ok("number_theory", f"prime factors of {n}: {factors}",
                   {"prime_factors_with_multiplicity": factors, "is_prime": _is_prime(n),
                    "fibonacci_at_or_below": [f for f in fib if f <= n]}, verified=verified,
                   verification="factor product and primality checked")

    def gcd_lcm(self, a: int, b: int) -> Dict[str, Any]:
        _integer(a, -10**12, 10**12, "a")
        _integer(b, -10**12, 10**12, "b")
        g = math.gcd(a, b)
        l = abs(a * b) // g if g else 0
        return _ok("gcd_lcm", f"gcd = {g}, lcm = {l}", {"gcd": g, "lcm": l},
                   verified=(g * l == abs(a * b)), verification="checked gcd*lcm = |a*b|")

    def combinatorics(self, kind: str, n: int, r: int) -> Dict[str, Any]:
        _integer(n, 0, 1000, "n")
        _integer(r, 0, n, "r")
        if kind not in ("combination", "permutation"):
            raise ScienceError("kind must be combination or permutation")
        value = math.comb(n, r) if kind == "combination" else math.perm(n, r)
        return _ok(kind, f"{kind}({n},{r}) = {value}", value)

    def solve_inequality_linear(self, a: float, b: float, c: float, op: str) -> Dict[str, Any]:
        """Solve a*x+b <op> c. Sample verification is not a formal proof."""
        _finite(a, b, c)
        compare = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
        if op not in compare:
            raise ScienceError("op must be one of <, <=, >, >=")
        if a == 0:
            holds = compare[op](b, c)
            return _ok("inequality", f"{b} {op} {c} is {'true' if holds else 'false'} for all x",
                       {"all_x": holds}, verified=True, verification="constant comparison")
        bound = (c - b) / a
        if not math.isfinite(bound) or abs(bound) > 1e12:
            raise ScienceError("bound is out of range")
        eff = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[op] if a < 0 else op
        offset = max(1.0, abs(bound) * 1e-6)
        sample = bound + (offset if eff in (">", ">=") else -offset)
        check = compare[op](a * sample + b, c)
        return _ok("inequality", f"x {eff} {bound:.10g}", {"bound": bound, "effective_op": eff},
                   verified=None, sample_satisfies=check,
                   verification="one satisfying sample checked against original inequality; solution set not independently proved")

    def ode_rk4(self, dydt: str, x0: float, y0: float, x_end: float, steps: int = 200) -> Dict[str, Any]:
        """Numerical RK4 with a Richardson-style error estimate, not a proof."""
        from ml.tools.math_engine import safe_evaluate
        _finite(x0, y0, x_end)
        _integer(steps, 1, 5000, "steps")
        if not isinstance(dydt, str) or not 0 < len(dydt) <= 256:
            raise ScienceError("dydt expression must be 1..256 characters")

        def f(x: float, y: float) -> float:
            expr = re.sub(r"\by\b", f"({y!r})", dydt)
            expr = re.sub(r"\bx\b", f"({x!r})", expr)
            return safe_evaluate(expr)

        def run(n: int) -> float:
            h = (x_end - x0) / n
            x, y = x0, y0
            for _ in range(n):
                k1 = f(x, y); k2 = f(x + h/2, y + h*k1/2)
                k3 = f(x + h/2, y + h*k2/2); k4 = f(x + h, y + h*k3)
                y += h * (k1 + 2*k2 + 2*k3 + k4) / 6
                x += h
                if not math.isfinite(y):
                    raise ScienceError("ODE solution diverged")
            return y

        coarse, fine = run(steps), run(steps * 2)
        estimate = abs(fine - coarse) / 15.0
        tolerance = 1e-6 * max(1.0, abs(fine))
        return _ok("ode_rk4", f"y({x_end}) ≈ {fine:.10g} (estimated error {estimate:.2e})",
                   {"x_end": x_end, "y": fine, "error_estimate": estimate},
                   method="RK4 with step doubling", tolerance=tolerance, converged=estimate <= tolerance,
                   verification="step-doubling estimate only; convergence is not a rigorous error bound")

    def minimize_scalar(self, expression: str, lo: float, hi: float) -> Dict[str, Any]:
        from ml.tools.math_engine import safe_evaluate
        _finite(lo, hi)
        if lo >= hi or not isinstance(expression, str) or not 0 < len(expression) <= 256:
            raise ScienceError("require a non-empty expression and lo < hi")
        def f(x: float) -> float:
            return safe_evaluate(re.sub(r"\bx\b", f"({x!r})", expression))
        original_lo, original_hi = lo, hi
        gr = (math.sqrt(5) - 1) / 2
        c, d = hi - gr * (hi-lo), lo + gr * (hi-lo)
        for _ in range(200):
            if hi-lo < 1e-12 * max(1.0, abs(lo), abs(hi)):
                break
            if f(c) < f(d):
                hi, d = d, c
                c = hi - gr * (hi-lo)
            else:
                lo, c = c, d
                d = lo + gr * (hi-lo)
        x = (lo + hi) / 2
        return _ok("minimize_scalar", f"minimum candidate near x = {x:.10g}, f = {f(x):.10g}",
                   {"x": x, "f": f(x), "bracket_width": hi-lo, "initial_bounds": [original_lo, original_hi]},
                   assumption="objective is unimodal on the interval",
                   verification="bracket convergence only; global optimality not verified")

    _UNITS = {
        "m": ("length", 1.0), "km": ("length", 1000.0), "cm": ("length", .01),
        "mm": ("length", .001), "inch": ("length", .0254), "ft": ("length", .3048),
        "mile": ("length", 1609.344), "s": ("time", 1.0), "min": ("time", 60.0),
        "h": ("time", 3600.0), "kg": ("mass", 1.0), "g": ("mass", .001),
        "lb": ("mass", .45359237), "m/s": ("speed", 1.0), "km/h": ("speed", 1000/3600),
    }

    # Long/plural spellings captured by the NL converter ("100 kilometers to
    # miles") mapped onto canonical _UNITS keys.
    _UNIT_ALIASES = {
        "meter": "m", "meters": "m", "metre": "m", "metres": "m",
        "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
        "centimeter": "cm", "centimeters": "cm", "centimetre": "cm", "centimetres": "cm",
        "millimeter": "mm", "millimeters": "mm", "millimetre": "mm", "millimetres": "mm",
        "inches": "inch", "foot": "ft", "feet": "ft",
        "mile": "mile", "miles": "mile",
        "second": "s", "seconds": "s", "sec": "s", "secs": "s",
        "minute": "min", "minutes": "min", "mins": "min",
        "hour": "h", "hours": "h", "hr": "h", "hrs": "h",
        "kilogram": "kg", "kilograms": "kg", "kgs": "kg",
        "gram": "g", "grams": "g", "gms": "g",
        "pound": "lb", "pounds": "lb", "lbs": "lb",
        "kilometers/hour": "km/h", "kilometres/hour": "km/h",
        "meters/second": "m/s", "metres/second": "m/s",
    }

    @classmethod
    def _canonical_unit(cls, name: str) -> str:
        key = name.strip().lower()
        return cls._UNIT_ALIASES.get(key, key)

    def convert_temperature(self, value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
        """Affine temperature conversion via Celsius (not a ratio unit)."""
        _finite(value)
        aliases = {"fahrenheit": "F", "f": "F", "°f": "F", "celsius": "C", "celcius": "C",
                   "centigrade": "C", "c": "C", "°c": "C", "kelvin": "K", "k": "K"}

        def _norm(u: str) -> str:
            key = str(u).strip().lower()
            if key not in aliases:
                raise ScienceError(f"unknown temperature unit: {u}")
            return aliases[key]

        def _to_c(v: float, u: str) -> float:
            return {"F": (v - 32) * 5 / 9, "C": v, "K": v - 273.15}[u]

        def _from_c(v: float, u: str) -> float:
            return {"F": v * 9 / 5 + 32, "C": v, "K": v + 273.15}[u]

        src, dst = _norm(from_unit), _norm(to_unit)
        result = _from_c(_to_c(float(value), src), dst)
        return _ok("convert_temperature", f"{value} °{src} = {result:.10g} °{dst}", result,
                   verified=math.isclose(_to_c(result, dst), _to_c(float(value), src), rel_tol=1e-12, abs_tol=1e-9),
                   verification="round trip through Celsius checked")

    def convert_units(self, value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
        _finite(value)
        if not isinstance(from_unit, str) or not isinstance(to_unit, str):
            raise ScienceError("unit names must be strings")
        from_unit = self._canonical_unit(from_unit)
        to_unit = self._canonical_unit(to_unit)
        a, b = self._UNITS.get(from_unit), self._UNITS.get(to_unit)
        if not a or not b:
            raise ScienceError("unknown unit; supported: " + ", ".join(sorted(self._UNITS)))
        if a[0] != b[0]:
            raise ScienceError(f"incompatible dimensions: {a[0]} vs {b[0]}")
        result = value * a[1] / b[1]
        return _ok("convert_units", f"{value} {from_unit} = {result:.10g} {to_unit}", result,
                   verified=math.isclose(result * b[1] / a[1], value, rel_tol=1e-12, abs_tol=1e-12),
                   verification="conversion round trip checked")

    def formal_check(self, kind: str, statement: str) -> Dict[str, Any]:
        if not isinstance(kind, str) or not isinstance(statement, str) or len(statement) > 5000:
            raise ScienceError("checker kind and a statement of at most 5000 characters are required")
        tool = {"lean": "lean", "z3": "z3", "isabelle": "isabelle"}.get(kind.lower())
        if tool is None:
            raise ScienceError("formal checker kind must be lean, z3, or isabelle")
        present = bool(shutil.which(tool))
        return {"status": "available_not_run" if present else "unavailable", "operation": "formal_check",
                "checker": tool, "statement": statement, "verified": False,
                "answer": "Checker detected but not run; statement is not verified." if present else
                          f"{tool} is not installed; statement is not verified.",
                "provenance": "none (no proof checked)"}

    def solve(self, text: str) -> Dict[str, Any]:
        if not isinstance(text, str) or not 0 < len(text) <= 1000:
            raise ScienceError("text must be 1..1000 characters")
        t, low = text.strip(), text.lower()
        # Standard sin(1) notation is radians. Degrees are used only when
        # explicitly supplied; direct /science/compute trig takes degrees.
        m = re.search(r"\b(sin|cos|tan)\s*\(?\s*(-?[\d\.]+)\s*(°|degrees?)\s*\)?", low)
        if m:
            return self.trig(m.group(1), float(m.group(2)))
        m = re.fullmatch(r"\s*(sin|cos|tan)\s*\(\s*(-?[\d\.]+)\s*\)\s*\??\s*", low)
        if m:
            radians = float(m.group(2))
            _finite(radians)
            func = m.group(1)
            if func == "tan" and abs(math.cos(radians)) < 1e-12:
                raise ScienceError("tangent is undefined at this angle")
            value = {"sin": math.sin, "cos": math.cos, "tan": math.tan}[func](radians)
            return _ok("trig", f"{func}({radians} rad) = {value:.10g}", value,
                       radians=radians, verification="floating-point result; not an independent proof")
        _temp_unit = r"(fahrenheit|celsius|celcius|centigrade|kelvin|°f|°c|f|c|k)"
        m = re.search(rf"(-?[\d\.]+)\s*(?:degrees?\s*)?{_temp_unit}\b.*?\b(?:to|in)\s+(?:degrees?\s*)?{_temp_unit}\b", low)
        if m:
            return self.convert_temperature(float(m.group(1)), m.group(2), m.group(3))
        m = re.search(r"convert\s+(-?[\d\.]+)\s*([a-z/]+)\s+to\s+([a-z/]+)", low)
        if m:
            return self.convert_units(float(m.group(1)), m.group(2), m.group(3))
        m = re.search(r"\bgcd\s*(?:of\s+)?\(?\s*(\d+)\s*(?:,|and)\s*(\d+)\)?", low)
        if m:
            return self.gcd_lcm(int(m.group(1)), int(m.group(2)))
        m = re.search(r"(\d+)\s*(?:choose|combinations? of)\s*(\d+)", low)
        if m:
            return self.combinatorics("combination", int(m.group(1)), int(m.group(2)))
        m = re.search(r"prime factors? of\s+(\d+)", low)
        if m:
            return self.number_theory(int(m.group(1)))
        m = re.search(r"hypotenuse\s+(?:of\s+)?(?:legs?\s+)?(-?[\d\.]+)\s*(?:and|,)\s*(-?[\d\.]+)", low)
        if m:
            return self.pythagorean(float(m.group(1)), float(m.group(2)))
        # "hypotenuse of a right triangle with legs 6 and 8" (WP74 battery:
        # reached the specialist, which answered 20 instead of 10).
        m = re.search(r"hypotenuse.*?legs?\s+(-?[\d\.]+)\s*(?:and|,|&)\s*(-?[\d\.]+)", low)
        if m:
            return self.pythagorean(float(m.group(1)), float(m.group(2)))
        m = re.search(r"legs?\s+(-?[\d\.]+)\s*(?:and|,|&)\s*(-?[\d\.]+).*?hypotenuse", low)
        if m:
            return self.pythagorean(float(m.group(1)), float(m.group(2)))
        m = re.search(r"area of (?:a )?circle.*?radius\s+(-?[\d\.]+)", low)
        if m:
            return self.circle(float(m.group(1)))
        m = re.search(r"(-?[\d\.]+)\s*x\s*([\+\-])\s*(-?[\d\.]+)\s*(<=|>=|<|>)\s*(-?[\d\.]+)", low)
        if m:
            a = float(m.group(1)); b = float(m.group(3)) * (1 if m.group(2) == "+" else -1)
            return self.solve_inequality_linear(a, b, float(m.group(5)), m.group(4))
        return {"status": "unsupported", "operation": "science_router",
                "answer": "No supported science operation matched; use /api/math/solve for arithmetic/algebra/calculus.",
                "verified": False, "provenance": "none"}


def _is_prime(n: int) -> bool:
    if n < 2: return False
    if n % 2 == 0: return n == 2
    for d in range(3, math.isqrt(n) + 1, 2):
        if n % d == 0: return False
    return True


def solve_science(text: str) -> Dict[str, Any]:
    return ScienceEngine().solve(text)
