"""Tree-of-Thoughts search — branch, evaluate, prune, deepen."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]
ScoreFn = Callable[[str, str], float]


@dataclass
class ThoughtNode:
    text: str
    score: float
    depth: int
    parent_id: int | None = None
    children: list[int] = field(default_factory=list)


@dataclass
class ToTResult:
    best_path: list[str]
    best_score: float
    nodes: list[ThoughtNode]
    meta: dict[str, Any]


def _default_score(partial: str, goal: str) -> float:
    """Heuristic: reward goal-term overlap, structure, and length discipline."""
    text = partial.lower()
    goal_terms = [t for t in goal.lower().replace("?", " ").split() if len(t) > 3]
    hits = sum(1 for t in goal_terms if t in text)
    structure = 0.15 if any(m in text for m in ("because", "therefore", "step", "so ")) else 0.0
    length_pen = max(0.0, (len(partial) - 800) / 2000.0)
    return hits / max(1, len(goal_terms)) + structure - length_pen


class TreeOfThoughts:
    """BFS/beam Tree-of-Thoughts over a generate function."""

    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        score_fn: ScoreFn | None = None,
        beam_width: int = 3,
        branches: int = 3,
        max_depth: int = 3,
    ):
        self.generate_fn = generate_fn
        self.score_fn = score_fn or _default_score
        self.beam_width = max(1, beam_width)
        self.branches = max(1, branches)
        self.max_depth = max(1, max_depth)

    def search(self, goal: str, *, seed: str = "") -> ToTResult:
        root = ThoughtNode(text=seed or f"Goal: {goal}", score=0.0, depth=0)
        nodes: list[ThoughtNode] = [root]
        frontier = [0]

        for depth in range(1, self.max_depth + 1):
            candidates: list[tuple[float, int, ThoughtNode]] = []
            for parent_idx in frontier:
                parent = nodes[parent_idx]
                prompt = (
                    f"Expand one next reasoning step toward the goal.\n"
                    f"Goal: {goal}\n"
                    f"So far:\n{parent.text}\n"
                    f"Next step:"
                )
                for _ in range(self.branches):
                    step = self.generate_fn(prompt).strip()
                    if not step:
                        continue
                    combined = f"{parent.text}\n{step}".strip()
                    score = self.score_fn(combined, goal)
                    child = ThoughtNode(
                        text=combined,
                        score=score,
                        depth=depth,
                        parent_id=parent_idx,
                    )
                    candidates.append((score, parent_idx, child))

            if not candidates:
                break
            candidates.sort(key=lambda x: x[0], reverse=True)
            next_frontier: list[int] = []
            for score, parent_idx, child in candidates[: self.beam_width]:
                idx = len(nodes)
                nodes.append(child)
                nodes[parent_idx].children.append(idx)
                next_frontier.append(idx)
            frontier = next_frontier

        # pick best leaf
        best_idx = max(range(len(nodes)), key=lambda i: nodes[i].score)
        path: list[str] = []
        cur: int | None = best_idx
        while cur is not None:
            path.append(nodes[cur].text)
            cur = nodes[cur].parent_id
        path.reverse()

        return ToTResult(
            best_path=path,
            best_score=nodes[best_idx].score,
            nodes=nodes,
            meta={
                "beam_width": self.beam_width,
                "branches": self.branches,
                "max_depth": self.max_depth,
                "expanded": len(nodes),
            },
        )
