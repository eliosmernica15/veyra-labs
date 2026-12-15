"""MCTS Self-Consistency — tree search whose leaf values come from multi-sample agreement.

Combines Monte-Carlo Tree Search over partial solutions with self-consistency voting
at terminals. High agreement → high leaf value; disagreement expands more.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class Node:
    text: str
    parent: int | None = None
    children: list[int] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0
    terminal: bool = False


@dataclass
class MCTSSelfConsistencyResult:
    answer: str
    agreement: float
    votes: dict[str, int]
    nodes_expanded: int
    simulations: int
    meta: dict[str, Any]


def _normalize(text: str) -> str:
    return " ".join(text.strip().lower().split())


class MCTSSelfConsistency:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        simulations: int = 24,
        branching: int = 3,
        max_depth: int = 3,
        leaf_samples: int = 3,
        exploration: float = 1.4,
        seed: int = 11,
    ) -> None:
        self.generate_fn = generate_fn
        self.simulations = max(1, simulations)
        self.branching = max(1, branching)
        self.max_depth = max(1, max_depth)
        self.leaf_samples = max(1, leaf_samples)
        self.exploration = exploration
        self.rng = random.Random(seed)

    def _ucb(self, node: Node, parent_visits: int) -> float:
        if node.visits == 0:
            return float("inf")
        exploit = node.value / node.visits
        explore = self.exploration * math.sqrt(math.log(max(1, parent_visits)) / node.visits)
        return exploit + explore

    def _expand(self, nodes: list[Node], idx: int, question: str) -> None:
        parent = nodes[idx]
        for b in range(self.branching):
            step = self.generate_fn(
                f"Question: {question}\nPartial reasoning:\n{parent.text}\n"
                f"Continue with a distinct next step #{b + 1} (1-2 sentences):"
            ).strip() or f"step-{b}"
            child = Node(text=f"{parent.text}\n{step}".strip(), parent=idx)
            cid = len(nodes)
            nodes.append(child)
            parent.children.append(cid)

    def _leaf_vote(self, question: str, state: str) -> tuple[str, float, Counter[str]]:
        answers: list[str] = []
        for i in range(self.leaf_samples):
            ans = self.generate_fn(
                f"Question: {question}\nReasoning so far:\n{state}\n"
                f"Final answer only (sample {i + 1}):"
            ).strip()
            if ans:
                answers.append(ans)
        if not answers:
            return "", 0.0, Counter()
        counts = Counter(_normalize(a) for a in answers)
        best_norm, best_n = counts.most_common(1)[0]
        # Map back to original casing of a matching answer.
        best = next(a for a in answers if _normalize(a) == best_norm)
        agreement = best_n / len(answers)
        return best, agreement, counts

    def search(self, question: str) -> MCTSSelfConsistencyResult:
        nodes = [Node(text="")]
        best_answer = ""
        best_agreement = -1.0
        best_votes: Counter[str] = Counter()

        for _ in range(self.simulations):
            # Select
            idx = 0
            depth = 0
            while nodes[idx].children and not nodes[idx].terminal and depth < self.max_depth:
                parent = nodes[idx]
                idx = max(parent.children, key=lambda c: self._ucb(nodes[c], parent.visits))
                depth += 1

            # Expand if needed
            if depth < self.max_depth and not nodes[idx].children and not nodes[idx].terminal:
                self._expand(nodes, idx, question)
                if nodes[idx].children:
                    idx = self.rng.choice(nodes[idx].children)

            # Evaluate leaf via self-consistency
            answer, agreement, votes = self._leaf_vote(question, nodes[idx].text)
            nodes[idx].terminal = True
            reward = agreement
            if agreement > best_agreement and answer:
                best_agreement = agreement
                best_answer = answer
                best_votes = votes

            # Backprop
            cur: int | None = idx
            while cur is not None:
                nodes[cur].visits += 1
                nodes[cur].value += reward
                cur = nodes[cur].parent

        if not best_answer:
            best_answer = self.generate_fn(f"Answer briefly:\n{question}").strip()
            best_agreement = 0.0

        return MCTSSelfConsistencyResult(
            answer=best_answer,
            agreement=round(max(0.0, best_agreement), 4),
            votes=dict(best_votes),
            nodes_expanded=len(nodes),
            simulations=self.simulations,
            meta={"algorithm": "mcts_self_consistency", "max_depth": self.max_depth},
        )
