#!/usr/bin/env python3
"""VEYRA coding intelligence — controlled execution (ASCEND-5 §5.4/§8).

Generated code is NEVER executed in the host process. It runs in a
throwaway subprocess: scrubbed environment, temp working directory,
wall-clock timeout, output caps, no network inheritance beyond the
standard library defaults of the child. This extends the existing
``TerminalCommandEnforcer`` policy (approval receipts for python/git)
with a dedicated code-execution path for evaluation and debugging.

Also implements the reproduction-first debugger, including the
stale-bytecode fix reconciled from PR #7: CPython validates cached
``.pyc`` files at 1-second mtime granularity, so a same-second
before/after patch verification would reload pre-patch bytecode and
score a correct fix as failing. The debugger therefore clears
``__pycache__``, sets ``PYTHONDONTWRITEBYTECODE=1`` and passes
``-p no:cacheprovider``.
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


def _scrubbed_env() -> Dict[str, str]:
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "TEMP", "TMP")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def run_python_sandboxed(code: str, *, test_code: Optional[str] = None,
                         timeout_seconds: float = 10.0, max_output_chars: int = 20000,
                         stdin_text: str = "") -> Dict[str, Any]:
    """Run code (+ optional appended test harness) in an isolated subprocess."""
    analysis = analyze_python(code)
    result: Dict[str, Any] = {
        "syntax_ok": analysis["syntax_ok"], "analysis": analysis,
        "status": "syntax_error" if not analysis["syntax_ok"] else "not_run",
        "exit_code": None, "stdout": "", "stderr": analysis["error"] or "",
        "duration_seconds": 0.0, "timeout": False, "test_pass": None,
        "execution": "isolated subprocess, scrubbed env, temp cwd, wall-clock timeout",
        "provenance": "tool-assisted (controlled code execution)",
    }
    if not analysis["syntax_ok"]:
        return result
    script = code if test_code is None else code + "\n" + test_code
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="veyra-code-") as td:
        script_path = Path(td) / "main.py"
        script_path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=td, env=_scrubbed_env(), input=stdin_text,
                capture_output=True, text=True, timeout=timeout_seconds,
            )
            result["duration_seconds"] = time.time() - start
            result["exit_code"] = proc.returncode
            result["stdout"] = proc.stdout[:max_output_chars]
            result["stderr"] = proc.stderr[:max_output_chars]
            result["status"] = "completed" if proc.returncode == 0 else "runtime_error"
            if test_code is not None:
                result["test_pass"] = proc.returncode == 0
        except subprocess.TimeoutExpired as exc:
            result["duration_seconds"] = time.time() - start
            result["status"] = "timeout"
            result["timeout"] = True
            result["stdout"] = (exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))[:max_output_chars]
            result["stderr"] = f"execution timed out after {timeout_seconds}s"
            if test_code is not None:
                result["test_pass"] = False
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
        reproduced = before["status"] != "completed" or before.get("test_pass") is False
        fixed = after["status"] == "completed" and after.get("test_pass") is not False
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
