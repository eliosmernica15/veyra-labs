#!/usr/bin/env python3
"""Local mirror of the Soren CI hardening gates (WP39).

Runs compileall, then ruff and mypy over the scoped Soren packages when those
tools are installed, then the Soren unit-test subset. Missing tools are
reported, never silently treated as passes.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPED = [
    "ml/models/soren.py", "ml/serving", "ml/training/distributed",
    "ml/training/job_launcher.py", "ml/training/checkpoint_hub.py",
    "ml/training/hf_cli.py", "ml/data/withdrawal.py",
    "ml/data/soren_dataset_manifest.py", "ml/foundation/qwen_compat.py",
    "ml/foundation/teacher_distillation.py", "ml/security",
    "services/api/model_service.py",
]


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=False).returncode


def main() -> int:
    failures = 0
    failures += _run([sys.executable, "-m", "compileall", "-q", "ml", "services", "scripts"]) != 0
    for tool in ("ruff", "mypy"):
        if shutil.which(tool) or _run([sys.executable, "-m", tool, "--version"]) == 0:
            if tool == "ruff":
                failures += _run([sys.executable, "-m", "ruff", "check", *SCOPED]) != 0
            else:
                failures += _run([sys.executable, "-m", "mypy", "--config-file", "pyproject.toml"]) != 0
        else:
            print(f"[skip] {tool} not installed - install it to run this gate locally", flush=True)
    failures += _run([sys.executable, "-m", "pytest", "tests/unit/test_soren_ci_hardening.py",
                      "tests/unit/test_soren_workflow_configs.py", "-q"]) != 0
    print("FAIL" if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
