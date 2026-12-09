"""Computer / browser use action protocol (gated — never auto-executes)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

ACTION_RE = re.compile(r"<<<COMPUTER>>>\s*(\{.*?\})\s*<<<END_COMPUTER>>>", re.DOTALL)

ALLOWED_ACTIONS = frozenset({
    "screenshot",
    "click",
    "type",
    "key",
    "scroll",
    "navigate",
    "wait",
    "drag",
})


@dataclass(frozen=True)
class ComputerAction:
    action: str
    args: dict[str, Any]
    raw: str


def parse_computer_actions(text: str) -> list[ComputerAction]:
    actions: list[ComputerAction] = []
    for match in ACTION_RE.finditer(text):
        raw = match.group(1).strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        action = payload.get("action")
        args = payload.get("args", {})
        if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
            continue
        if not isinstance(args, dict):
            continue
        actions.append(ComputerAction(action=action, args=args, raw=raw))
    return actions


def format_computer_result(action: str, result: Any) -> str:
    body = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    return f"<<<COMPUTER_RESULT action=\"{action}\">>>\n{body}\n<<<END_COMPUTER_RESULT>>>"


def computer_system_preamble() -> str:
    return (
        "You may propose computer/browser actions with:\n"
        '<<<COMPUTER>>>{"action":"click","args":{"x":10,"y":20}}<<<END_COMPUTER>>>\n'
        f"Allowed actions: {', '.join(sorted(ALLOWED_ACTIONS))}.\n"
        "Actions are proposals only and require human approval before execution."
    )
