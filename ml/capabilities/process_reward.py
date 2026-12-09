"""Process reward model signals — score intermediate reasoning steps."""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class StepScore:
    step: str
    score: float
    reasons: tuple[str, ...]


def score_step(step: str, *, goal: str = "") -> StepScore:
    text = step.strip()
    reasons: list[str] = []
    score = 0.5
    if len(text.split()) >= 4:
        score += 0.1
        reasons.append("sufficient_detail")
    if re.search(r"\b(because|therefore|so|thus)\b", text, re.I):
        score += 0.1
        reasons.append("causal_language")
    if re.search(r"\d", text):
        score += 0.05
        reasons.append("numeric_content")
    if goal:
        overlap = len(set(goal.casefold().split()) & set(text.casefold().split()))
        if overlap:
            score += min(0.2, overlap * 0.05)
            reasons.append("goal_overlap")
    if re.search(r"\b(idk|guess|whatever)\b", text, re.I):
        score -= 0.2
        reasons.append("low_confidence_language")
    if len(text) < 8:
        score -= 0.2
        reasons.append("too_short")
    return StepScore(step=text, score=max(0.0, min(1.0, score)), reasons=tuple(reasons))


def score_trace(steps: list[str], *, goal: str = "") -> list[StepScore]:
    return [score_step(step, goal=goal) for step in steps]


def aggregate_process_reward(scores: list[StepScore]) -> float:
    if not scores:
        return 0.0
    return sum(item.score for item in scores) / len(scores)
