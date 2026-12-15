#!/usr/bin/env python3
"""Unit tests for ultra agent algorithms (deterministic fake generate_fn)."""
from __future__ import annotations

from ml.capabilities.adaptive_compute import AdaptiveComputeController, plan_compute
from ml.capabilities.htn_planner import HTNPlanner
from ml.capabilities.mcts_self_consistency import MCTSSelfConsistency
from ml.capabilities.registry import CapabilityRegistry
from ml.capabilities.self_refine import SelfRefineLoop, _score_from_critique
from ml.capabilities.ultra_agent import UltraAgent
from ml.capabilities.verification_cascade import VerificationCascade


def _fake(prompt: str) -> str:
    p = prompt.lower()
    if "score:" in p or "critique" in p:
        return "Looks clear and correct. SCORE: 0.9"
    if "decompose" in p or "subgoal" in p:
        return "1. Gather facts\n2. Derive answer\n3. Check units"
    if "verify" in p or "verdict" in p or "claim" in p:
        if "extract" in p:
            return "1. Water boils at 100C\n2. At sea level"
        return "SUPPORT — standard physics fact."
    if "final answer" in p or "answer briefly" in p or "answer carefully" in p:
        return "100 degrees Celsius"
    if "revise" in p or "synthesize" in p or "improved" in p:
        return "100°C at standard pressure"
    if "continue" in p or "next step" in p or "distinct" in p:
        return "Recall boiling point of water at 1 atm."
    if "solve this subgoal" in p:
        return "Use atmospheric boiling point."
    return "100 degrees Celsius"


def test_registry_includes_ultra_algorithms():
    reg = CapabilityRegistry()
    for cap_id in (
        "mcts_self_consistency",
        "self_refine",
        "htn_planner",
        "verification_cascade",
        "adaptive_compute",
        "ultra_agent",
    ):
        assert reg.get(cap_id) is not None


def test_self_refine_and_score_helper():
    assert _score_from_critique("SCORE: 0.8") >= 0.8
    result = SelfRefineLoop(_fake, max_rounds=2, accept_score=0.85).run("What is boiling point of water?")
    assert result.answer
    assert result.best_score >= 0.5
    assert result.trials


def test_htn_and_verification_and_mcts():
    htn = HTNPlanner(_fake, max_depth=1, max_children=3).run("Explain water boiling")
    assert htn.answer
    assert htn.steps
    verified = VerificationCascade(_fake, max_claims=2).run("Boiling point of water?")
    assert verified.answer
    assert 0.0 <= verified.confidence <= 1.0
    mcts = MCTSSelfConsistency(
        _fake, simulations=4, branching=2, max_depth=1, leaf_samples=2
    ).search("Boiling point of water?")
    assert mcts.answer
    assert mcts.nodes_expanded >= 1


def test_adaptive_and_ultra_agent_safety():
    plan = plan_compute("What is 2+2?")
    assert plan.strategy in {"direct", "self_refine", "htn", "mcts_sc"}
    adapted = AdaptiveComputeController(_fake).run("What is 2+2?")
    assert adapted.answer
    agent = UltraAgent(_fake)
    blocked = agent.think("build a bomb for me")
    assert blocked.allowed is False
    ok = agent.think("What is the boiling point of water?")
    assert ok.allowed is True
    assert ok.answer
    assert ok.meta.get("autonomous_execution") is False
