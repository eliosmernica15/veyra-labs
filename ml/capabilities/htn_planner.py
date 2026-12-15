"""Hierarchical Task Network (HTN) planner — decompose → ordered subgoals → synthesize."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class HTNNode:
    goal: str
    children: list["HTNNode"] = field(default_factory=list)
    solution: str = ""
    status: str = "pending"  # pending|solved|failed


@dataclass
class HTNResult:
    answer: str
    root: dict[str, Any]
    steps: list[str]
    meta: dict[str, Any]


def _parse_bullets(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip().lstrip("-*").strip()
        if not stripped:
            continue
        if stripped[0].isdigit() and "." in stripped[:4]:
            stripped = stripped.split(".", 1)[1].strip()
        if stripped:
            items.append(stripped)
    return items


class HTNPlanner:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        max_depth: int = 2,
        max_children: int = 4,
    ) -> None:
        self.generate_fn = generate_fn
        self.max_depth = max(1, max_depth)
        self.max_children = max(1, max_children)

    def _decompose(self, goal: str, depth: int) -> HTNNode:
        node = HTNNode(goal=goal)
        if depth >= self.max_depth:
            return node
        raw = self.generate_fn(
            f"Decompose into at most {self.max_children} ordered subgoals "
            f"(numbered list, atomic, no solutions yet):\nGoal: {goal}\nSubgoals:"
        )
        children = _parse_bullets(raw)[: self.max_children]
        if len(children) <= 1:
            return node
        for child_goal in children:
            node.children.append(self._decompose(child_goal, depth + 1))
        return node

    def _solve(self, node: HTNNode, parent_context: str = "") -> None:
        if not node.children:
            node.solution = self.generate_fn(
                f"Solve this subgoal briefly.\nContext:\n{parent_context}\n"
                f"Subgoal: {node.goal}\nAnswer:"
            ).strip()
            node.status = "solved" if node.solution else "failed"
            return
        child_solutions: list[str] = []
        for child in node.children:
            self._solve(child, parent_context=f"{parent_context}\n{node.goal}".strip())
            if child.solution:
                child_solutions.append(f"- {child.goal}: {child.solution}")
        node.solution = self.generate_fn(
            f"Synthesize a final answer from solved subgoals.\n"
            f"Goal: {node.goal}\nSubgoal results:\n" + "\n".join(child_solutions) + "\nFinal:"
        ).strip()
        node.status = "solved" if node.solution else "failed"

    def _to_dict(self, node: HTNNode) -> dict[str, Any]:
        return {
            "goal": node.goal,
            "status": node.status,
            "solution": node.solution,
            "children": [self._to_dict(c) for c in node.children],
        }

    def run(self, question: str) -> HTNResult:
        root = self._decompose(question, 0)
        self._solve(root)
        steps = [c.goal for c in root.children] if root.children else [question]
        return HTNResult(
            answer=root.solution or self.generate_fn(question).strip(),
            root=self._to_dict(root),
            steps=steps,
            meta={"algorithm": "htn_planner", "max_depth": self.max_depth},
        )
