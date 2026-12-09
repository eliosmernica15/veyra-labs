#!/usr/bin/env python3
"""Coding analysis and fail-closed isolated Python execution.

Untrusted code is never executed in the host process. Linux user, mount,
PID and network namespaces, bounded scratch storage, resource limits and
capability dropping are enforced by ml.tools.sandbox. If isolation cannot
be established the operation returns unavailable; it never falls back to
an ordinary subprocess. This is not a multi-tenant VM security boundary.
"""
from __future__ import annotations

import ast
import os
import statistics
import subprocess
import sys
import tempfile
import textwrap
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


def analyze_python(code: str) -> Dict[str, Any]:
    """Static analysis: syntax, functions, classes, imports, complexity."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"syntax_ok": False, "error": str(exc), "functions": [], "classes": [], "imports": []}
    functions, classes, imports = [], [], []
    max_complexity = 1
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
            branches = sum(1 for n in ast.walk(node)
                           if isinstance(n, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.comprehension)))
            max_complexity = max(max_complexity, 1 + branches)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    return {"syntax_ok": True, "error": None, "functions": functions, "classes": classes,
            "imports": sorted(set(imports)), "max_cyclomatic_complexity": max_complexity,
            "lines": code.count("\n") + 1}


def run_python_sandboxed(code: str, *, test_code: Optional[str] = None,
                         timeout_seconds: float = 10.0, max_output_chars: int = 20000,
                         stdin_text: str = "") -> Dict[str, Any]:
    """Execute only inside the fail-closed kernel namespace sandbox."""
    from ml.tools.sandbox import run_isolated_python
    analysis = analyze_python(code)
    if not analysis["syntax_ok"]:
        return {"syntax_ok": False, "analysis": analysis, "status": "syntax_error",
                "exit_code": None, "stdout": "", "stderr": analysis["error"],
                "duration_seconds": 0.0, "timeout": False, "test_pass": None,
                "execution": "not run (syntax error)", "provenance": "tool-assisted (static analysis)"}
    has_tests = isinstance(test_code, str) and bool(test_code.strip())
    # Completion marker avoids treating sys.exit(0) before the tests as a pass.
    # It is not a tamper-resistant proof against adversarial submitted code.
    marker = "VEYRA_TESTS_FINISHED_" + uuid.uuid4().hex if has_tests else None
    script = code if not has_tests else code + "\n" + test_code + (
        f"\nimport sys as _veyra_test_sys\n_veyra_test_sys.stdout.write({chr(10) + marker + chr(10)!r})\n")
    result = run_isolated_python(script, timeout_seconds=timeout_seconds,
                                 max_output_chars=max_output_chars, stdin_text=stdin_text)
    result["syntax_ok"] = True
    result["analysis"] = analysis
    observed = bool(marker and marker in result["stdout"])
    if marker:
        result["stdout"] = result["stdout"].replace("\n" + marker + "\n", "\n")
    result["test_pass"] = (result["status"] == "completed" and observed and not result.get("output_truncated")) if has_tests else None
    result["test_completion_observed"] = observed if has_tests else None
    return result


class CodeEngine:
    """Code generation evaluation, debugging and test execution."""

    def evaluate_code(self, code: str, test_code: Optional[str] = None,
                      timeout_seconds: float = 10.0) -> Dict[str, Any]:
        return run_python_sandboxed(code, test_code=test_code, timeout_seconds=timeout_seconds)

    def reproduction_first_debug(self, buggy_code: str, fixed_code: str,
                                 test_code: str, timeout_seconds: float = 20.0) -> Dict[str, Any]:
        """Verify a fix the PR #7 way: reproduce failure, patch, re-verify.

        Bytecode caches are cleared and disabled so the post-patch run
        cannot silently reuse pre-patch ``.pyc`` output (the exact
        defect that made a correct fix score as failing in PR #7).
        """
        before = run_python_sandboxed(buggy_code, test_code=test_code, timeout_seconds=timeout_seconds)
        after = run_python_sandboxed(fixed_code, test_code=test_code, timeout_seconds=timeout_seconds)
        reproduced = before["status"] == "runtime_error" and before.get("test_pass") is False
        fixed = after["status"] == "completed" and after.get("test_pass") is True
        return {"status": "success" if (reproduced and fixed) else "unverified",
                "bug_reproduced_before_patch": reproduced,
                "tests_pass_after_patch": fixed,
                "verified": bool(reproduced and fixed),
                "before": {"status": before["status"], "stderr": before["stderr"][:500]},
                "after": {"status": after["status"], "stdout": after["stdout"][:500],
                          "stderr": after["stderr"][:500]},
                "stale_bytecode_guard": "PYTHONDONTWRITEBYTECODE=1 + fresh temp dir per run",
                "provenance": "tool-assisted (controlled code execution)"}

    def generate_unit_tests(self, code: str, function_name: str) -> str:
        """Template test harness for a pure function (deterministic scaffolding)."""
        analysis = analyze_python(code)
        if function_name not in analysis["functions"]:
            raise ValueError(f"function {function_name!r} not found in code")
        return (
            f"# Auto-generated smoke tests for {function_name} (review expected values before use)\n"
            f"def test_{function_name}_exists():\n    assert callable({function_name})\n"
        )

    def repo_analysis(self, root: Path) -> Dict[str, Any]:
        """Language/source inventory of a repository tree (bounded scan)."""
        exts: Dict[str, int] = {}
        total_lines = 0
        files = 0
        for path in root.rglob("*"):
            if any(part.startswith(".") or part in ("node_modules", "__pycache__", "venv", ".git")
                   for part in path.parts):
                continue
            if not path.is_file() or files >= 5000:
                continue
            ext = path.suffix.lower() or "(none)"
            exts[ext] = exts.get(ext, 0) + 1
            files += 1
            if ext in (".py", ".js", ".ts", ".java", ".c", ".cpp", ".cs", ".rs", ".sql", ".html", ".css"):
                try:
                    total_lines += path.read_text(encoding="utf-8", errors="ignore").count("\n") + 1
                except OSError:
                    pass
        return {"status": "success", "root": str(root), "files_scanned": files,
                "total_source_lines": total_lines,
                "by_extension": dict(sorted(exts.items(), key=lambda kv: -kv[1])),
                "provenance": "tool-assisted (static repository analysis)"}
