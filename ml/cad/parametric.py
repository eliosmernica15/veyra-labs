"""Validated parametric primitive designs and optional isolated CadQuery STEP.

Dimensions are supplied as finite numbers in millimetres, not arbitrary code.
A fixed script is generated; it is run only in the fail-closed namespace
sandbox. If CadQuery or isolation is missing, the script and analytic volume
are returned as pending, never as a fabricated STEP artifact. This is a small
primitive catalogue, not a general-purpose CAD kernel.
"""
from __future__ import annotations

import base64
import hashlib
import math
from typing import Any, Dict, Mapping


_SCHEMAS = {"box": ("length", "width", "height"),
            "cylinder": ("radius", "height"),
            "rounded_plate": ("length", "width", "thickness", "corner_radius")}


def _validate(kind: str, params: Mapping[str, float]) -> Dict[str, float]:
    if kind not in _SCHEMAS:
        raise ValueError("unsupported CAD primitive")
    if not isinstance(params, Mapping) or set(params) != set(_SCHEMAS[kind]):
        raise ValueError(f"{kind} requires exactly: {', '.join(_SCHEMAS[kind])}")
    values = {}
    for key in _SCHEMAS[kind]:
        v = params[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v <= 10000:
            raise ValueError(f"{key} must be a finite number in (0, 10000] mm")
        values[key] = float(v)
    if kind == "rounded_plate" and values["corner_radius"] >= min(values["length"], values["width"]) / 2:
        raise ValueError("corner_radius must be less than half the shorter side")
    return values


def analytic_volume(kind: str, params: Mapping[str, float]) -> float:
    p = _validate(kind, params)
    if kind == "box":
        return p["length"] * p["width"] * p["height"]
    if kind == "cylinder":
        return math.pi * p["radius"] ** 2 * p["height"]
    return (p["length"] * p["width"] - (4 - math.pi) * p["corner_radius"] ** 2) * p["thickness"]


def generate_cadquery_script(kind: str, params: Mapping[str, float]) -> str:
    p = _validate(kind, params)
    if kind == "box":
        build = f"result = cq.Workplane('XY').box({p['length']!r}, {p['width']!r}, {p['height']!r})"
    elif kind == "cylinder":
        build = f"result = cq.Workplane('XY').cylinder({p['height']!r}, {p['radius']!r})"
    else:
        build = (f"result = cq.Workplane('XY').box({p['length']!r}, {p['width']!r}, "
                 f"{p['thickness']!r}).edges('|Z').fillet({p['corner_radius']!r})")
    return ("import cadquery as cq\n" + build + "\n"
            "cq.exporters.export(result, '/work/part.step')\n"
            "print('VEYRA_VOLUME', result.val().Volume())\n"
            "import base64\n"
            "with open('/work/part.step', 'rb') as handle:\n"
            "    print('VEYRA_STEP', base64.b64encode(handle.read()).decode('ascii'))\n")


def build_cad(kind: str, params: Mapping[str, float]) -> Dict[str, Any]:
    """Attempt an isolated STEP build; artifact is returned, not written to host."""
    p = _validate(kind, params)
    script = generate_cadquery_script(kind, p)
    expected = analytic_volume(kind, p)
    result: Dict[str, Any] = {"status": "pending", "operation": "cad_build", "kind": kind,
            "parameters_mm": p, "script": script, "analytic_volume_mm3": expected,
            "step_exported": False, "provenance": "tool_computed (analytic primitive; STEP pending)"}
    from ml.tools.code_engine import run_python_sandboxed
    run = run_python_sandboxed(script, timeout_seconds=30, max_output_chars=900_000)
    if run["status"] == "unavailable":
        result["answer"] = "STEP not built: kernel isolation unavailable. " + run["stderr"][:300]
        return result
    if run["status"] != "completed":
        missing = "No module named 'cadquery'" in run["stderr"]
        result["status"] = "pending" if missing else "error"
        result["answer"] = ("STEP not built: CadQuery is not installed in the isolated runtime." if missing
                            else "STEP build failed or timed out in the isolated runtime.")
        result["detail"] = run["stderr"][:500]
        return result
    volume = None
    encoded = None
    try:
        for line in run["stdout"].splitlines():
            if line.startswith("VEYRA_VOLUME "):
                volume = float(line.split(" ", 1)[1])
            elif line.startswith("VEYRA_STEP "):
                encoded = line.split(" ", 1)[1]
        data = base64.b64decode(encoded, validate=True) if encoded else b""
    except (ValueError, TypeError):
        data = b""
    if run.get("output_truncated") or not data.startswith(b"ISO-10303-21;") or volume is None or not math.isfinite(volume):
        result.update(status="error", answer="CAD output was missing, truncated, or not recognizable as STEP.")
        return result
    match = math.isclose(volume, expected, rel_tol=1e-6, abs_tol=1e-6)
    result.update(status="success" if match else "unverified", cadquery_volume_mm3=volume,
                  volume_match=match, step_exported=True, step_base64=encoded,
                  step_bytes=len(data), step_sha256=hashlib.sha256(data).hexdigest(),
                  provenance="tool_verified (CadQuery volume checked against analytic formula)" if match
                             else "tool_computed (STEP volume differs from analytic formula)")
    return result
