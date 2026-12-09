"""Critique → revise loop for answer quality improvement."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CritiqueResult:
    critique: str
    revised_answer: str
    issues: tuple[str, ...]


def build_critique_prompt(question: str, draft_answer: str) -> str:
    return (
        "Instruction: Critique the draft answer for factual errors, missing steps, "
        "and unclear reasoning. List issues briefly, then provide an improved answer "
        "as 'Revised: <answer>'.\n"
        f"Question: {question}\n"
        f"Draft: {draft_answer}\n"
        "Response:"
    )


def parse_critique(text: str) -> CritiqueResult:
    revised = ""
    issues: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("revised:"):
            revised = stripped.split(":", 1)[1].strip()
        elif stripped.startswith(("-", "*", "•")) or stripped[:1].isdigit():
            issues.append(stripped.lstrip("-*•0123456789. ").strip())
    if not revised:
        # Fallback: last non-empty line
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        revised = lines[-1] if lines else text.strip()
    return CritiqueResult(
        critique=text.strip(),
        revised_answer=revised,
        issues=tuple(issue for issue in issues if issue),
    )


def should_revise(*, confidence: float, min_confidence: float = 0.6, issue_count: int = 0) -> bool:
    if issue_count > 0:
        return True
    return confidence < min_confidence
