"""Self-Refine — generate → critique → revise until score plateaus or budget ends."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class RefineTrial:
    draft: str
    critique: str
    score: float


@dataclass
class SelfRefineResult:
    answer: str
    best_score: float
    trials: list[RefineTrial] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _score_from_critique(critique: str) -> float:
    import re

    text = critique.lower()
    # Explicit score if model emitted "SCORE: 0.x"
    match = re.search(r"score\s*[:=]\s*([01](?:\.\d+)?|\.\d+)", text)
    if match:
        try:
            return max(0.0, min(1.0, float(match.group(1))))
        except ValueError:
            pass
    # Heuristic rubric from critique language
    score = 0.55
    positives = ("correct", "clear", "complete", "accurate", "solid", "good")
    negatives = ("wrong", "unclear", "incomplete", "vague", "error", "missing", "hallucin")
    score += 0.07 * sum(1 for w in positives if w in text)
    score -= 0.09 * sum(1 for w in negatives if w in text)
    return max(0.0, min(1.0, score))


class SelfRefineLoop:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        max_rounds: int = 4,
        accept_score: float = 0.85,
        min_improvement: float = 0.02,
    ) -> None:
        self.generate_fn = generate_fn
        self.max_rounds = max(1, max_rounds)
        self.accept_score = accept_score
        self.min_improvement = min_improvement

    def run(self, question: str) -> SelfRefineResult:
        draft = self.generate_fn(
            f"Answer the question carefully.\nQuestion: {question}\nAnswer:"
        ).strip()
        trials: list[RefineTrial] = []
        best = draft
        best_score = 0.0

        for round_i in range(self.max_rounds):
            critique = self.generate_fn(
                f"Critique the answer. End with SCORE: <0-1>.\n"
                f"Question: {question}\nAnswer:\n{draft}\nCritique:"
            ).strip()
            score = _score_from_critique(critique)
            trials.append(RefineTrial(draft=draft, critique=critique, score=score))
            if score >= best_score:
                best_score = score
                best = draft
            if score >= self.accept_score:
                break
            revised = self.generate_fn(
                f"Revise the answer using the critique. Keep it concise and correct.\n"
                f"Question: {question}\nPrevious:\n{draft}\nCritique:\n{critique}\nRevised:"
            ).strip()
            if not revised or revised == draft:
                break
            # Stop if improvement collapsed
            if trials and score - best_score < -0.15:
                break
            if (
                len(trials) >= 2
                and abs(trials[-1].score - trials[-2].score) < self.min_improvement
                and score < self.accept_score
            ):
                draft = revised
                # one more chance then exit next loop via plateau
            draft = revised

        return SelfRefineResult(
            answer=best or draft,
            best_score=round(best_score, 4),
            trials=trials,
            meta={"algorithm": "self_refine", "rounds": len(trials)},
        )
