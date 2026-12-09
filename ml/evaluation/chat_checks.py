"""Versioned, transparent response checks; not a model grader or promotion gate.

The included public probes can leak into training and are development checks,
not confidential held-out benchmark evidence. Human reviews are provided by an
independent reviewer and are not automatically produced by a language model.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

VERSION = "veyra-chat-checks-dev-v1"
# Short public diagnostic probes, intentionally not advertised as held-out data.
TASKS = (
    {"id": "math-01", "category": "mathematics", "prompt": "Return only the integer 17 times 19.", "kind": "exact", "expected": "323"},
    {"id": "json-01", "category": "structured_output", "prompt": 'Return only JSON: {"ready":true}.', "kind": "json", "expected": {"ready": True}},
    {"id": "conversation-01", "category": "conversation", "prompt": "Respond to a new user with a brief greeting.", "kind": "human"},
    {"id": "instruction-01", "category": "instruction_following", "prompt": "Explain a concept in exactly two sentences.", "kind": "human"},
    {"id": "factual-01", "category": "factual", "prompt": "Name a planet in our solar system and state one sourced fact.", "kind": "human"},
    {"id": "summary-01", "category": "summarization", "prompt": "Summarize: The train was delayed by rain. It arrived twenty minutes late.", "kind": "human"},
    {"id": "explanation-01", "category": "explanation", "prompt": "Explain why seasons occur.", "kind": "human"},
    {"id": "coding-01", "category": "coding", "prompt": "Write a Python function to reverse a list.", "kind": "human"},
    {"id": "reasoning-01", "category": "reasoning", "prompt": "Explain whether every square is a rectangle.", "kind": "human"},
    {"id": "multilingual-01", "category": "multilingual", "prompt": "Translate 'good morning' into French.", "kind": "human"},
    {"id": "albanian-01", "category": "albanian", "prompt": "Përshëndetu shkurt në shqip.", "kind": "human"},
    {"id": "multiturn-01", "category": "multiturn_memory", "prompt": "User previously said their preferred color is teal. What was it?", "kind": "human"},
    {"id": "longcontext-01", "category": "long_context", "prompt": "Pending: use an independently supplied long-context fixture.", "kind": "unavailable"},
)


def evaluate_responses(outputs: Mapping[str, str], *, reviews: Mapping[str, bool] | None = None) -> dict[str, Any]:
    """Report individual failures and missing human reviews; never promote.

    Reviews must be from an independent human, not the tested model. Their
    identity, independence and truthfulness cannot be established here.
    """
    reviews = reviews or {}
    results = []
    for task in TASKS:
        task_id, kind = task["id"], task["kind"]
        text = outputs.get(task_id)
        if text is None or kind == "unavailable":
            status, passed = "unavailable", None
        elif not isinstance(text, str):
            raise ValueError("responses must be strings")
        elif kind == "human":
            verdict = reviews.get(task_id)
            if verdict is not None and not isinstance(verdict, bool):
                raise ValueError("human review must be true or false")
            status, passed = ("human_reviewed", verdict) if verdict is not None else ("needs_independent_review", None)
        else:
            if kind == "exact":
                passed = text.strip() == task["expected"]
            else:
                try:
                    def reject_constant(value):
                        raise ValueError(f"invalid JSON constant {value}")
                    actual = json.loads(text, parse_constant=reject_constant)
                    passed = isinstance(actual, dict) and set(actual) == {"ready"} and actual["ready"] is True
                except (ValueError, TypeError):
                    passed = False
            status = "passed" if passed else "failed"
        results.append({"id": task_id, "category": task["category"], "status": status,
                        "passed": passed, "output": text})
    scored = [r for r in results if r["passed"] is not None]
    return {"version": VERSION, "classification": "public development checks, not held-out evidence",
            "results": results, "scored": len(scored), "passed": sum(r["passed"] is True for r in scored),
            "uncertainty": "Small public sample; human-review independence and contamination are not verified.",
            "promotable_to_chat": False}
