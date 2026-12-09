"""Chain-of-thought parsing and self-consistency aggregation."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

COT_BLOCK_RE = re.compile(
    r"(?:Reasoning|Thought|Chain[- ]of[- ]Thought)\s*:\s*(.*?)(?:\n\s*(?:Answer|Final|Conclusion)\s*:)",
    re.IGNORECASE | re.DOTALL,
)
ANSWER_RE = re.compile(
    r"(?:Answer|Final|Conclusion)\s*:\s*(.+?)(?:\n|$)",
    re.IGNORECASE | re.DOTALL,
)
STEP_RE = re.compile(r"(?:^|\n)\s*(?:Step\s*\d+\s*:?|[-*•]|\d+\.)\s*(.+)")


@dataclass(frozen=True)
class CoTParse:
    reasoning: str
    answer: str
    steps: tuple[str, ...]
    raw: str


def build_cot_prompt(question: str, *, with_steps: bool = True) -> str:
    guidance = (
        "Think step by step. Write your reasoning, then end with "
        "'Answer: <final answer>' on its own line."
    )
    if with_steps:
        guidance = (
            "Think step by step. Number each step. Then end with "
            "'Answer: <final answer>' on its own line."
        )
    return f"Instruction: {guidance}\nQuestion: {question}\nResponse:"


def parse_cot(text: str) -> CoTParse:
    raw = text.strip()
    answer_match = ANSWER_RE.search(raw)
    answer = answer_match.group(1).strip() if answer_match else raw.strip().splitlines()[-1].strip()
    reasoning_match = COT_BLOCK_RE.search(raw)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()
    elif answer_match:
        reasoning = raw[: answer_match.start()].strip()
    else:
        reasoning = raw
    steps = tuple(match.group(1).strip() for match in STEP_RE.finditer(raw) if match.group(1).strip())
    return CoTParse(reasoning=reasoning, answer=answer, steps=steps, raw=raw)


def normalize_answer(answer: str) -> str:
    cleaned = answer.strip().casefold()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.strip(" .,;:!?\"'`")
    return cleaned


def self_consistency_vote(answers: Iterable[str]) -> tuple[str, float, dict[str, int]]:
    """Majority vote over normalized answers. Returns (winner, confidence, counts)."""
    normalized = [normalize_answer(answer) for answer in answers if answer and answer.strip()]
    if not normalized:
        return "", 0.0, {}
    counts = Counter(normalized)
    winner, winner_count = counts.most_common(1)[0]
    confidence = winner_count / len(normalized)
    # Return a representative original-casing answer when possible
    for original in answers:
        if normalize_answer(original) == winner:
            return original.strip(), confidence, dict(counts)
    return winner, confidence, dict(counts)
