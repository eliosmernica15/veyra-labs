"""Meta-prompting — model writes/improves its own system prompts and plans."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

GenerateFn = Callable[[str], str]


@dataclass
class MetaPromptResult:
    system_prompt: str
    strategy_notes: str
    checklist: list[str]


class MetaPrompter:
    def __init__(self, generate_fn: GenerateFn):
        self.generate_fn = generate_fn

    def design(self, task: str, *, base_persona: str = "Veyra research assistant") -> MetaPromptResult:
        raw = self.generate_fn(
            f"Design an optimal system prompt and approach for this task.\n"
            f"Persona: {base_persona}\n"
            f"Task: {task}\n"
            f"Return sections:\nSYSTEM:\nSTRATEGY:\nCHECKLIST:\n"
        )
        system = ""
        strategy = ""
        checklist: list[str] = []
        section = None
        for line in raw.splitlines():
            up = line.strip().upper()
            if up.startswith("SYSTEM"):
                section = "system"
                continue
            if up.startswith("STRATEGY"):
                section = "strategy"
                continue
            if up.startswith("CHECKLIST"):
                section = "checklist"
                continue
            if section == "system":
                system += line + "\n"
            elif section == "strategy":
                strategy += line + "\n"
            elif section == "checklist":
                item = line.strip("-* \t")
                if item:
                    checklist.append(item)
        if not system.strip():
            system = (
                f"You are {base_persona}. Be precise, cite uncertainty, "
                f"and solve the task: {task}"
            )
        return MetaPromptResult(
            system_prompt=system.strip(),
            strategy_notes=strategy.strip(),
            checklist=checklist[:12],
        )

    def apply(self, task: str, user_message: str) -> str:
        designed = self.design(task)
        return (
            f"{designed.system_prompt}\n\n"
            f"Strategy notes: {designed.strategy_notes}\n"
            f"Checklist: {', '.join(designed.checklist)}\n\n"
            f"User: {user_message}\nAssistant:"
        )
