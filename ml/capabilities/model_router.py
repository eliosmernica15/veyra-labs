"""Model cascade / router — cheap model first, escalate on uncertainty."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class RouteDecision:
    tier: str
    reason: str
    confidence: float


@dataclass
class RoutedResult:
    answer: str
    decision: RouteDecision
    attempts: list[dict[str, Any]] = field(default_factory=list)


def estimate_difficulty(prompt: str) -> float:
    p = prompt.lower()
    score = 0.2
    if len(prompt) > 400:
        score += 0.15
    if any(k in p for k in ("prove", "optimize", "debug", "architect", "multi-step", "tradeoff")):
        score += 0.35
    if any(k in p for k in ("code", "python", "sql", "algorithm")):
        score += 0.2
    if "?" in prompt and prompt.count("?") > 1:
        score += 0.1
    return min(1.0, score)


def estimate_confidence(answer: str) -> float:
    a = answer.lower().strip()
    if not a:
        return 0.0
    hedges = sum(a.count(h) for h in ("maybe", "not sure", "unclear", "i think", "possibly"))
    length_ok = 0.35 if 20 <= len(a.split()) <= 400 else 0.15
    structure = 0.25 if any(s in a for s in ("because", "therefore", "step", "1.", "- ")) else 0.1
    hedge_pen = min(0.4, hedges * 0.12)
    return max(0.0, min(1.0, 0.3 + length_ok + structure - hedge_pen))


class ModelRouter:
    """Routes across draft / standard / deep tiers with escalation."""

    def __init__(
        self,
        *,
        draft_fn: GenerateFn,
        standard_fn: GenerateFn | None = None,
        deep_fn: GenerateFn | None = None,
        min_confidence: float = 0.62,
    ):
        self.draft_fn = draft_fn
        self.standard_fn = standard_fn or draft_fn
        self.deep_fn = deep_fn or standard_fn or draft_fn
        self.min_confidence = min_confidence

    def route(self, prompt: str) -> RoutedResult:
        difficulty = estimate_difficulty(prompt)
        attempts: list[dict[str, Any]] = []

        if difficulty < 0.35:
            ans = self.draft_fn(prompt)
            conf = estimate_confidence(ans)
            attempts.append({"tier": "draft", "confidence": conf})
            if conf >= self.min_confidence:
                return RoutedResult(
                    answer=ans,
                    decision=RouteDecision("draft", "easy+confident", conf),
                    attempts=attempts,
                )

        ans = self.standard_fn(prompt)
        conf = estimate_confidence(ans)
        attempts.append({"tier": "standard", "confidence": conf})
        if conf >= self.min_confidence and difficulty < 0.75:
            return RoutedResult(
                answer=ans,
                decision=RouteDecision("standard", "mid difficulty", conf),
                attempts=attempts,
            )

        deep = self.deep_fn(
            f"Think carefully with explicit steps before answering.\n{prompt}"
        )
        conf = estimate_confidence(deep)
        attempts.append({"tier": "deep", "confidence": conf})
        return RoutedResult(
            answer=deep,
            decision=RouteDecision("deep", "escalated", conf),
            attempts=attempts,
        )
