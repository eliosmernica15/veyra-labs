"""Language Agent Tree Search (LATS) — MCTS-style planning over thoughts/tools."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class LATSNode:
    state: str
    visits: int = 0
    value: float = 0.0
    children: list[int] = field(default_factory=list)
    parent: int | None = None
    action: str = ""


@dataclass
class LATSResult:
    best_trajectory: list[str]
    best_value: float
    nodes_expanded: int
    meta: dict[str, Any]


class LATSPlanner:
    """Monte-Carlo tree search over generated actions/thoughts."""

    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        simulations: int = 16,
        branching: int = 3,
        max_depth: int = 4,
        exploration: float = 1.25,
        seed: int = 7,
    ):
        self.generate_fn = generate_fn
        self.simulations = max(1, simulations)
        self.branching = max(1, branching)
        self.max_depth = max(1, max_depth)
        self.exploration = exploration
        self.rng = random.Random(seed)

    def _ucb(self, node: LATSNode, parent_visits: int) -> float:
        if node.visits == 0:
            return float("inf")
        exploit = node.value / node.visits
        explore = self.exploration * math.sqrt(math.log(max(1, parent_visits)) / node.visits)
        return exploit + explore

    def _expand(self, nodes: list[LATSNode], idx: int, goal: str) -> list[int]:
        parent = nodes[idx]
        kids: list[int] = []
        for b in range(self.branching):
            action = self.generate_fn(
                f"Propose next distinct action/thought #{b+1} for goal.\n"
                f"Goal: {goal}\nState:\n{parent.state}\nAction:"
            ).strip() or f"think-{b}"
            child_state = f"{parent.state}\n> {action}".strip()
            child = LATSNode(state=child_state, parent=idx, action=action)
            cid = len(nodes)
            nodes.append(child)
            parent.children.append(cid)
            kids.append(cid)
        return kids

    def _rollout(self, state: str, goal: str, depth_left: int) -> float:
        cur = state
        for _ in range(depth_left):
            step = self.generate_fn(
                f"Continue briefly toward the goal.\nGoal: {goal}\nState:\n{cur}\nNext:"
            ).strip()
            if not step:
                break
            cur = f"{cur}\n{step}"
        # value: overlap + terminal keyword bonus
        g_terms = [t for t in goal.lower().split() if len(t) > 3]
        hits = sum(1 for t in g_terms if t in cur.lower())
        done = 0.25 if any(k in cur.lower() for k in ("final", "answer", "done", "therefore")) else 0.0
        return min(1.0, hits / max(1, len(g_terms)) + done)

    def search(self, goal: str) -> LATSResult:
        nodes: list[LATSNode] = [LATSNode(state=f"Goal: {goal}")]
        for _ in range(self.simulations):
            # select
            idx = 0
            depth = 0
            while nodes[idx].children and depth < self.max_depth:
                parent = nodes[idx]
                idx = max(parent.children, key=lambda c: self._ucb(nodes[c], parent.visits or 1))
                depth += 1
            # expand
            if depth < self.max_depth and not nodes[idx].children:
                kids = self._expand(nodes, idx, goal)
                idx = self.rng.choice(kids)
                depth += 1
            # simulate
            value = self._rollout(nodes[idx].state, goal, max(0, self.max_depth - depth))
            # backprop
            cur: int | None = idx
            while cur is not None:
                nodes[cur].visits += 1
                nodes[cur].value += value
                cur = nodes[cur].parent

        # best child trajectory by visit count
        path = [nodes[0].state]
        idx = 0
        while nodes[idx].children:
            idx = max(nodes[idx].children, key=lambda c: nodes[c].visits)
            path.append(nodes[idx].action or nodes[idx].state)
        best_value = nodes[idx].value / max(1, nodes[idx].visits)

        return LATSResult(
            best_trajectory=path,
            best_value=best_value,
            nodes_expanded=len(nodes),
            meta={"simulations": self.simulations, "branching": self.branching},
        )
