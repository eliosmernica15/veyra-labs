"""Code interpreter protocol — sandboxed execution contract (no auto-run)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

CODE_RE = re.compile(r"<<<PYTHON>>>\s*(.*?)\s*<<<END_PYTHON>>>", re.DOTALL)


@dataclass(frozen=True)
class CodeCell:
    code: str
    language: str = "python"


def parse_code_cells(text: str) -> list[CodeCell]:
    return [CodeCell(code=match.group(1).strip()) for match in CODE_RE.finditer(text) if match.group(1).strip()]


def format_execution_result(stdout: str, stderr: str = "", *, exit_code: int = 0) -> str:
    payload = {"stdout": stdout, "stderr": stderr, "exit_code": exit_code}
    return "<<<PYTHON_RESULT>>>\n" + json.dumps(payload, ensure_ascii=False) + "\n<<<END_PYTHON_RESULT>>>"


def static_safety_scan(code: str) -> list[str]:
    """Reject obviously dangerous patterns before any sandbox run."""
    lowered = code.casefold()
    issues: list[str] = []
    banned = (
        "os.system",
        "subprocess",
        "socket",
        "__import__('os')",
        "open('/etc",
        "shutil.rmtree",
        "pathlib.Path('/')",
        "eval(",
        "exec(",
    )
    for item in banned:
        if item in lowered:
            issues.append(f"banned_pattern:{item}")
    return issues


def interpreter_preamble() -> str:
    return (
        "For calculations or small programs, propose code as:\n"
        "<<<PYTHON>>>\nprint(2+2)\n<<<END_PYTHON>>>\n"
        "Code runs only in an approved sandbox; never assume execution succeeded."
    )
