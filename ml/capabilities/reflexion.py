"""Reflexion — act, self-critique, retry with verbal reinforcement."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]
JudgeFn = Callable[[str, str], float]


@dataclass
class ReflexionTrial:
    attempt: str
    reflection: str
    score: float


@dataclass
class ReflexionResult:
    best: str
    best_score: float
    trials: list[ReflexionTrial] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def _heuristic_judge(answer: str, goal: str) -> float:
    a = answer.lower()
    g_terms = [t for t in goal.lower().split() if len(t) > 3]
    overlap = sum(1 for t in g_terms if t in a) / max(1, len(g_terms))
    structure = 0.2 if len(answer.split()) >= 12 else 0.0
    hedge_pen = 0.1 if a.count("maybe") + a.count("not sure") > 2 else 0.0
    return max(0.0, min(1.0, overlap + structure - hedge_pen))


class ReflexionLoop:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        judge_fn: JudgeFn | None = None,
        max_trials: int = 3,
        score_threshold: float = 0.72,
    ):
        self.generate_fn = generate_fn
        self.judge_fn = judge_fn or _heuristic_judge
        self.max_trials = max(1, max_trials)
        self.score_threshold = score_threshold

    def run(self, goal: str) -> ReflexionResult:
        memory: list[str] = []
        trials: list[ReflexionTrial] = []
        best = ""
        best_score = -1.0

        for i in range(self.max_trials):
            mem_block = "\n".join(f"Prior reflection {j+1}: {m}" for j, m in enumerate(memory))
            prompt = (
                f"Solve the task. Use prior reflections to avoid repeating mistakes.\n"
                f"Task: {goal}\n{mem_block}\nAttempt {i+1}:"
            )
            attempt = self.generate_fn(prompt).strip()
            score = self.judge_fn(attempt, goal)
            reflection = self.generate_fn(
                f"Critique this attempt and write one concrete improvement for the next try.\n"
                f"Task: {goal}\nAttempt:\n{attempt}\nScore hint: {score:.2f}\nReflection:"
            ).strip()
            trials.append(ReflexionTrial(attempt=attempt, reflection=reflection, score=score))
            memory.append(reflection)
            if score > best_score:
                best_score = score
                best = attempt
            if score >= self.score_threshold:
                break

        return ReflexionResult(
            best=best,
            best_score=best_score,
            trials=trials,
            meta={"trials": len(trials), "threshold": self.score_threshold},
        )
