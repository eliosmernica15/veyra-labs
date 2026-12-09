"""Strategy ensemble — run multiple reasoning strategies and vote."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class EnsembleMember:
    strategy: str
    answer: str
    weight: float = 1.0


@dataclass
class EnsembleResult:
    answer: str
    strategy: str
    members: list[EnsembleMember] = field(default_factory=list)
    vote_margin: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


class StrategyEnsemble:
    def __init__(self, generate_fn: GenerateFn):
        self.generate_fn = generate_fn

    def run(self, query: str) -> EnsembleResult:
        prompts = {
            "direct": f"Answer concisely.\nQ: {query}\nA:",
            "cot": f"Think step by step, then give the final answer.\nQ: {query}\nReasoning:",
            "critique": (
                f"Draft an answer, then critique and improve it.\nQ: {query}\nImproved answer:"
            ),
        }
        members: list[EnsembleMember] = []
        for name, prompt in prompts.items():
            ans = self.generate_fn(prompt).strip()
            weight = {"direct": 0.8, "cot": 1.0, "critique": 1.1}.get(name, 1.0)
            members.append(EnsembleMember(strategy=name, answer=ans, weight=weight))

        # vote by normalized answer clusters (simple exact-norm match)
        scores: Counter[str] = Counter()
        reps: dict[str, EnsembleMember] = {}
        for m in members:
            key = _normalize(m.answer)[:240]
            scores[key] += m.weight
            reps.setdefault(key, m)
        if not scores:
            return EnsembleResult(answer="", strategy="empty", members=members)

        winner_key, top = scores.most_common(1)[0]
        second = scores.most_common(2)[1][1] if len(scores) > 1 else 0.0
        winner = reps[winner_key]
        return EnsembleResult(
            answer=winner.answer,
            strategy=f"ensemble:{winner.strategy}",
            members=members,
            vote_margin=float(top - second),
            meta={"clusters": len(scores), "top_score": top},
        )
