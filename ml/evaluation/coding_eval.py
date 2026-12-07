#!/usr/bin/env python3
"""Executable coding evaluation in an isolated subprocess sandbox (never raw in-process `exec()`)."""
from __future__ import annotations

import ast
from typing import Any, Dict

from ml.reasoning.engine import SandboxedCodeVerifier


DISALLOWED_AST_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open"})
DISALLOWED_IMPORTS = frozenset({"os", "sys", "subprocess", "shutil", "pathlib", "socket", "urllib", "http", "requests", "ctypes"})


def _check_sandbox_ast(code: str) -> tuple[bool, str | None]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"Syntax error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in DISALLOWED_IMPORTS:
                    return True, f"Disallowed import in untrusted evaluation: {root_mod}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in DISALLOWED_IMPORTS:
                return True, f"Disallowed import from in untrusted evaluation: {root_mod}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in DISALLOWED_AST_CALLS:
                return True, f"Disallowed builtin call in untrusted evaluation: {node.func.id}"
    return True, None


def evaluate_generated_code(
    generated_code: str,
    test_input: str = "1, 2",
    expected_output: Any = 3,
    entry_point: str = "add",
    timeout_seconds: float = 4.0,
) -> Dict[str, Any]:
    """Validate and execute generated Python code inside an isolated subprocess (`python -I`)."""
    result: Dict[str, Any] = {
        "code": generated_code,
        "syntax_ok": False,
        "runtime_ok": False,
        "test_pass": False,
        "exit_code": None,
        "stdout": "",
        "stderr": "",
        "execution_environment": "isolated_subprocess_python_I",
        "security_note": "Executed in isolated temp directory via `python -I` after AST import/builtin verification; never in-process exec().",
    }

    syntax_ok, block_reason = _check_sandbox_ast(generated_code)
    result["syntax_ok"] = syntax_ok
    if not syntax_ok:
        result["stderr"] = block_reason or "Syntax error"
        return result
    if block_reason is not None:
        result["stderr"] = block_reason
        return result

    assertions = (
        f"_actual = {entry_point}({test_input})\n"
        f"print(f'{entry_point}({test_input}) = {{_actual!r}}')\n"
        f"assert _actual == {expected_output!r}, f'Expected {expected_output!r}, got {{_actual!r}}'\n"
    )
    ver = SandboxedCodeVerifier.verify_python_solution(
        generated_code,
        assertions,
        timeout_seconds=timeout_seconds,
    )
    result["exit_code"] = ver.get("exit_code")
    result["stdout"] = ver.get("stdout", "").strip()
    result["stderr"] = ver.get("stderr", "").strip()
    result["runtime_ok"] = ver.get("exit_code") == 0 or "AssertionError" in result["stderr"]
    result["test_pass"] = bool(ver.get("passed"))
    return result
