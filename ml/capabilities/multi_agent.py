"""Multi-agent debate: proposer → critic → judge aggregation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


GenerateFn = Callable[[str], str]


@dataclass
class DebateTurn:
    role: str
    content: str


@dataclass
class DebateResult:
    question: str
    final_answer: str
    turns: list[DebateTurn] = field(default_factory=list)
    rounds: int = 0


def _extract_answer(text: str) -> str:
    for line in text.splitlines():
        if line.strip().lower().startswith("answer:"):
            return line.split(":", 1)[1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else text.strip()


class MultiAgentDebate:
    def __init__(self, generate_fn: GenerateFn, *, rounds: int = 2):
        if rounds <= 0:
            raise ValueError("rounds must be positive")
        self.generate_fn = generate_fn
        self.rounds = rounds

    def run(self, question: str) -> DebateResult:
        turns: list[DebateTurn] = []
        proposal = self.generate_fn(
            f"Instruction: Propose a careful answer. End with 'Answer: ...'\nQuestion: {question}\nResponse:"
        )
        turns.append(DebateTurn("proposer", proposal))
        current = _extract_answer(proposal)
        for round_idx in range(self.rounds):
            critique = self.generate_fn(
                "Instruction: Critique the draft for errors and gaps. List issues, then "
                f"suggest improvements.\nQuestion: {question}\nDraft: {current}\nResponse:"
            )
            turns.append(DebateTurn("critic", critique))
            revision = self.generate_fn(
                "Instruction: Revise the answer using the critique. End with 'Answer: ...'\n"
                f"Question: {question}\nDraft: {current}\nCritique: {critique}\nResponse:"
            )
            turns.append(DebateTurn("reviser", revision))
            current = _extract_answer(revision) or current
            # optional early stop if critic finds no issues
            if "no issues" in critique.casefold() or "looks good" in critique.casefold():
                break
        judgment = self.generate_fn(
            "Instruction: Choose the best final answer and write 'Answer: ...'\n"
            f"Question: {question}\nCandidate: {current}\nResponse:"
        )
        turns.append(DebateTurn("judge", judgment))
        final = _extract_answer(judgment) or current
        return DebateResult(question=question, final_answer=final, turns=turns, rounds=self.rounds)
