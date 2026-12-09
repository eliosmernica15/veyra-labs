#!/usr/bin/env python3
"""ASCEND-5 one-shot verification: hardware, registry hashes, security
invariants, tool-assisted math benchmark, coding benchmark harness and
checkpoint load checks. Writes runs/ascend5_verification.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> dict:
    from ml.hardware.inspector import detect_hardware
    from ml.registry.registry import ModelRegistry
    from ml.evaluation.benchmarks import evaluate_math_tool_assisted, evaluate_code_solutions
    from agent.core.config import AGENT_AUTONOMOUS_EXECUTION

    report: dict = {"hardware": detect_hardware(),
                    "autonomous_execution": AGENT_AUTONOMOUS_EXECUTION}
    registry = ModelRegistry()
    report["registry"] = registry.summary()
    report["registry_models"] = [
        {"model_id": r.model_id, "status": r.status, "origin": r.origin,
         "sha256": r.sha256} for r in registry.list_models()]

    math = evaluate_math_tool_assisted()
    math.pop("rows", None)
    report["math_tool_assisted"] = math

    solutions = {
        "add": "def add(a,b):\n    return a+b\n",
        "is_even": "def is_even(n):\n    return n % 2 == 0\n",
        "reverse_string": "def reverse_string(s):\n    return s[::-1]\n",
        "max_of_list": "def max_of_list(xs):\n    return max(xs)\n",
        "factorial": "def factorial(n):\n    import math\n    return math.factorial(n)\n",
    }
    report["coding_harness_reference_solutions"] = evaluate_code_solutions(solutions)

    loader_src = Path("ml/training/checkpoint.py").read_text()
    report["security"] = {
        "autonomous_false": AGENT_AUTONOMOUS_EXECUTION is False,
        "weights_only_loading": "weights_only=True" in loader_src and "weights_only=False" not in loader_src,
    }
    out = Path("runs/ascend5_verification.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("registry", "math_tool_assisted", "security")}, indent=2, default=str))
    print("coding harness pass_rate:", report["coding_harness_reference_solutions"]["pass_rate"])
    print("wrote", out)
    return report


if __name__ == "__main__":
    main()
