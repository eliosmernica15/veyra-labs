"""Adaptive compute allocator — spend more search only when uncertainty is high."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ml.capabilities.thinking_budget import estimate_difficulty

GenerateFn = Callable[[str], str]


@dataclass
class ComputePlan:
    difficulty: str
    strategy: str
    samples: int
    max_depth: int
    branches: int
    rationale: str


@dataclass
class AdaptiveComputeResult:
    answer: str
    plan: ComputePlan
    confidence: float
    meta: dict[str, Any]


def plan_compute(question: str) -> ComputePlan:
    difficulty = estimate_difficulty(question)
    words = len(question.split())
    if difficulty == "easy" and words < 18:
        return ComputePlan(
            difficulty=difficulty,
            strategy="direct",
            samples=1,
            max_depth=1,
            branches=1,
            rationale="Short easy query — single-shot answer.",
        )
    if difficulty == "medium" or words < 40:
        return ComputePlan(
            difficulty=difficulty,
            strategy="self_refine",
            samples=2,
            max_depth=2,
            branches=2,
            rationale="Medium complexity — critique/revise loop.",
        )
    if "plan" in question.lower() or "steps" in question.lower() or "how" in question.lower():
        return ComputePlan(
            difficulty=difficulty,
            strategy="htn",
            samples=3,
            max_depth=2,
            branches=3,
            rationale="Procedural/hard — hierarchical decomposition.",
        )
    return ComputePlan(
        difficulty=difficulty,
        strategy="mcts_sc",
        samples=3,
        max_depth=3,
        branches=3,
        rationale="Hard/ambiguous — MCTS self-consistency search.",
    )


class AdaptiveComputeController:
    """Routes to the cheapest strategy that still meets an agreement target."""

    def __init__(self, generate_fn: GenerateFn) -> None:
        self.generate_fn = generate_fn

    def run(self, question: str) -> AdaptiveComputeResult:
        from ml.capabilities.htn_planner import HTNPlanner
        from ml.capabilities.mcts_self_consistency import MCTSSelfConsistency
        from ml.capabilities.self_refine import SelfRefineLoop
        from ml.capabilities.verification_cascade import VerificationCascade

        plan = plan_compute(question)
        confidence = 0.5
        if plan.strategy == "direct":
            answer = self.generate_fn(f"Answer briefly and accurately:\n{question}").strip()
            confidence = 0.62
        elif plan.strategy == "self_refine":
            result = SelfRefineLoop(self.generate_fn, max_rounds=max(2, plan.samples)).run(question)
            answer, confidence = result.answer, result.best_score
        elif plan.strategy == "htn":
            result = HTNPlanner(
                self.generate_fn, max_depth=plan.max_depth, max_children=plan.branches
            ).run(question)
            answer, confidence = result.answer, 0.72
        else:
            result = MCTSSelfConsistency(
                self.generate_fn,
                simulations=max(8, plan.samples * 6),
                branching=plan.branches,
                max_depth=plan.max_depth,
                leaf_samples=plan.samples,
            ).search(question)
            answer, confidence = result.answer, result.agreement

        # Escalation: if still uncertain, run verification cascade once.
        if confidence < 0.55:
            verified = VerificationCascade(self.generate_fn).run(question)
            answer = verified.answer
            confidence = max(confidence, verified.confidence)
            plan = ComputePlan(
                difficulty=plan.difficulty,
                strategy=f"{plan.strategy}+verify",
                samples=plan.samples,
                max_depth=plan.max_depth,
                branches=plan.branches,
                rationale=plan.rationale + " Escalated to verification cascade.",
            )

        return AdaptiveComputeResult(
            answer=answer,
            plan=plan,
            confidence=round(confidence, 4),
            meta={"algorithm": "adaptive_compute", "strategy": plan.strategy},
        )
