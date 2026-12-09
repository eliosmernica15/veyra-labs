"""Adaptive thinking budget — allocate reasoning tokens by difficulty."""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ThinkingPlan:
    difficulty: str
    sample_count: int
    max_new_tokens: int
    use_critique: bool
    use_debate: bool
    strategy: str


def estimate_difficulty(question: str) -> str:
    q = question.casefold()
    hard_markers = ("prove", "optimize", "multi-step", "debug", "architect", "tradeoff", "derive")
    tool_markers = ("file", "search", "browse", "run code", "click")
    if any(marker in q for marker in tool_markers):
        return "tool"
    if len(question.split()) > 40 or any(marker in q for marker in hard_markers):
        return "hard"
    if re.search(r"\d+\s*[\+\-\*/]\s*\d+", q) or "what is" in q:
        return "easy"
    return "medium"


def plan_thinking(question: str) -> ThinkingPlan:
    difficulty = estimate_difficulty(question)
    if difficulty == "easy":
        return ThinkingPlan("easy", 1, 48, False, False, "cot")
    if difficulty == "medium":
        return ThinkingPlan("medium", 3, 80, True, False, "cot")
    if difficulty == "tool":
        return ThinkingPlan("tool", 1, 96, False, False, "react")
    return ThinkingPlan("hard", 5, 128, True, True, "cot")
