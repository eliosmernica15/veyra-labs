#!/usr/bin/env python3
"""Re-run local ASCEND-6 checks; output is evidence, not a model benchmark.

Writes an ignored JSON report. Does not download models, execute side effects
via the agent, modify the registry, or run third-party validators implicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def verification_exit_code(report: dict) -> int:
    """0=checks passed, 1=failed, 2=an isolation-dependent check unavailable."""
    math_result = report["math_tool_assisted"]
    cubes = report["cube_roundtrips"]
    if (report["autonomous_execution"] is not False or math_result["n"] <= 0 or
        math_result["correct"] != math_result["n"] or set(cubes) != {"ply", "glb_welded", "3mf"} or
        not all(row["valid"] and abs(row["volume"] - 8.0) < 1e-6 for row in cubes.values())):
        return 1
    if (report["sandbox_probe"]["status"] == "unavailable" or
        report["symbolic_derivative"].get("status") == "unavailable"):
        return 2
    coding = report["coding_reference_solutions_not_model_generation"]
    if report["sandbox_probe"]["status"] != "completed" or coding["n"] <= 0 or coding["passed"] != coding["n"]:
        return 1
    derivative = report["symbolic_derivative"]
    if derivative.get("status") != "success" or derivative.get("result") != "2*x + 3":
        return 1
    return 0


def main() -> int:
    from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
    from ml.evaluation.benchmarks import evaluate_code_solutions, evaluate_math_tool_assisted
    from ml.hardware.inspector import detect_hardware
    from ml.registry.registry import ModelRegistry
    from ml.spatial3d.engine import cube_mesh
    from ml.spatial3d.exporters import export_3mf, export_glb, export_ply, parse_3mf, parse_glb, parse_ply
    from ml.spatial3d.geometry_ops import validate_mesh
    from ml.tools.math_engine import MathEngine, MathError
    from ml.tools.sandbox import run_isolated_python
    from ml.tools.science_engine import ScienceEngine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/ascend6_verification.json"))
    args = parser.parse_args()
    report = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "hardware": detect_hardware(), "registry": ModelRegistry().summary(),
              "autonomous_execution": AGENT_AUTONOMOUS_EXECUTION,
              "note": "Registry lifecycle status is not proof of a loaded process or model capability."}
    probe = run_isolated_python("print('isolated')", timeout_seconds=5)
    report["sandbox_probe"] = {k: probe.get(k) for k in ("status", "isolation", "timeout", "duration_seconds")}
    math_result = evaluate_math_tool_assisted(seed=12345)
    math_result.pop("rows", None)
    report["math_tool_assisted"] = math_result
    reference = {"add": "def add(a,b): return a+b", "is_even": "def is_even(n): return n%2==0",
                 "reverse_string": "def reverse_string(s): return s[::-1]",
                 "max_of_list": "def max_of_list(xs): return max(xs)",
                 "factorial": "def factorial(n):\n import math\n return math.factorial(n)"}
    report["coding_reference_solutions_not_model_generation"] = evaluate_code_solutions(reference)
    try:
        report["symbolic_derivative"] = MathEngine().derivative("x**2 + 3*x")
    except MathError as exc:
        error = str(exc)
        unavailable = "worker unavailable" in error or "No module named 'sympy'" in error
        report["symbolic_derivative"] = {"status": "unavailable" if unavailable else "failed", "error": error}
    report["units"] = ScienceEngine().convert_units(100, "km/h", "m/s")
    cube = cube_mesh(2)
    loaded = {"ply": parse_ply(export_ply(cube)), "glb_welded": parse_glb(export_glb(cube), weld=True),
              "3mf": parse_3mf(export_3mf(cube))}
    report["cube_roundtrips"] = {name: {"valid": (v := validate_mesh(mesh))["valid"],
                                              "triangles": v["triangles"], "volume": v["volume"]}
                                     for name, mesh in loaded.items()}
    bundle = Path("apps/studio/vendor/veyra_three_viewer.min.js")
    report["viewer_bundle_sha256"] = hashlib.sha256(bundle.read_bytes()).hexdigest()
    report["limits"] = ["Basic mesh checks do not detect self-intersections or certify manufacturing.",
                        "Linux namespaces are defense in depth, not a multi-tenant security boundary.",
                        "No third-party foundation inference or CAD STEP export is tested by this script."]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({"sandbox": report["sandbox_probe"], "math": report["math_tool_assisted"],
                      "coding_reference_passed": report["coding_reference_solutions_not_model_generation"]["passed"],
                      "cube_roundtrips": report["cube_roundtrips"], "autonomous_execution": AGENT_AUTONOMOUS_EXECUTION}, indent=2))
    print(f"Wrote {args.output}")
    result = verification_exit_code(report)
    if result:
        print("Verification failed." if result == 1 else "An isolation-dependent check was unavailable.", file=sys.stderr)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
