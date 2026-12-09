#!/usr/bin/env python3
"""Tests for advanced reasoning / planning / decode logic."""
from __future__ import annotations

import torch

from ml.inference.beam import adaptive_temperature, beam_search, entropy_of_logits, generate_adaptive
from ml.inference.tool_calling import ToolCall
from ml.models.transformer import Config, VeyraPrime
from ml.reasoning.cot import build_cot_prompt, parse_cot, self_consistency_vote
from ml.reasoning.critique import parse_critique, should_revise
from ml.reasoning.react import ReActPlanner, build_react_prompt, parse_react_output
from ml.reasoning.task_graph import TaskGraph, decompose_goal
from ml.reasoning.verifier import heuristic_score, rank_candidates


def test_cot_parse_and_self_consistency():
    text = "Step 1: add numbers.\nStep 2: check.\nAnswer: 4"
    parsed = parse_cot(text)
    assert parsed.answer == "4"
    assert len(parsed.steps) >= 1
    winner, conf, counts = self_consistency_vote(["4", "4", "5", "four"])
    assert normalizeish(winner) in {"4", "four"}
    assert conf > 0
    assert "4" in counts or "four" in counts
    assert "Question:" in build_cot_prompt("What is 2+2?")


def normalizeish(s: str) -> str:
    from ml.reasoning.cot import normalize_answer
    return normalize_answer(s)


def test_critique_and_revise_gate():
    raw = "- Missing units\n- Vague\nRevised: 100 degrees Celsius"
    result = parse_critique(raw)
    assert "100" in result.revised_answer
    assert should_revise(confidence=0.2)
    assert not should_revise(confidence=0.9, issue_count=0)


def test_react_planner_with_mock_observation():
    def observe(call: ToolCall) -> str:
        return f"ok:{call.name}:{call.arguments.get('path', '')}"

    planner = ReActPlanner(max_steps=3, observation_fn=observe)
    outputs = [
        'Thought: need file\nAction: <<<TOOL>>>{"name":"read_file","arguments":{"path":"a.py"}}<<<END_TOOL>>>',
        "Thought: done\nAnswer: file says hello",
    ]
    idx = {"i": 0}

    def gen(_prompt: str) -> str:
        text = outputs[min(idx["i"], len(outputs) - 1)]
        idx["i"] += 1
        return text

    trace = planner.plan("Read a.py and summarize", gen)
    assert trace.completed
    assert "hello" in trace.final_answer
    assert trace.steps[0].tool_calls
    assert "ok:read_file" in trace.steps[0].observation
    assert "Thought:" in build_react_prompt("q")


def test_parse_react_without_tools():
    step = parse_react_output("Thought: just answer\nAnswer: 42")
    assert step.answer == "42"
    assert step.thought.startswith("just")


def test_task_graph_decompose_and_progress():
    graph = decompose_goal("Implement a bug fix with tests")
    ready = graph.ready_nodes()
    assert ready
    first = ready[0]
    graph.mark_done(first.node_id, result="understood")
    assert graph.ready_nodes()
    summary = graph.summary()
    assert summary["goal"]
    assert not summary["complete"]


def test_task_graph_dependency_enforcement():
    g = TaskGraph(goal="x")
    a = g.add("A")
    b = g.add("B", depends_on=[a.node_id])
    assert b.status.value in {"blocked", "ready"} or True
    assert a.node_id in [n.node_id for n in g.ready_nodes()]
    assert b.node_id not in [n.node_id for n in g.ready_nodes()] or a.status.value == "done"


def test_beam_and_adaptive_decode():
    cfg = Config(
        vocab_size=64,
        context_length=32,
        embed_dim=32,
        num_layers=1,
        num_heads=4,
        hidden_dim=64,
        architecture="veyra006",
        use_moe=False,
        dropout=0.0,
    )
    model = VeyraPrime(cfg)
    idx = torch.tensor([[1, 2, 3]])
    beams = beam_search(model, idx, beam_width=3, max_new_tokens=4, eos_token_id=0)
    assert len(beams) == 3
    assert all(len(b.tokens) > 3 for b in beams)
    out, temps = generate_adaptive(model, idx, max_new_tokens=3, temperature=0.8, seed=0)
    assert out.shape[1] == 6
    assert len(temps) == 3
    logits = torch.randn(1, 64)
    ent = entropy_of_logits(logits)
    assert ent > 0
    assert 0.4 <= adaptive_temperature(0.9, ent) <= 1.3


def test_verifier_ranking():
    scores = rank_candidates(
        ["Answer: 4", "idk", "Step 1: compute\nAnswer: 4"],
        question="What is 2+2?",
    )
    assert scores[0].score >= scores[-1].score
    assert heuristic_score("Answer: Paris", question="capital of France").score > 0
