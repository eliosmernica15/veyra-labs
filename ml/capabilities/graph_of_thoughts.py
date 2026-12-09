"""Graph-of-Thoughts — nodes as thoughts with aggregation/refinement edges."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class GoTNode:
    id: str
    text: str
    score: float = 0.0
    kind: str = "thought"  # thought | aggregate | refine


@dataclass
class GoTResult:
    final: str
    nodes: list[GoTNode]
    edges: list[tuple[str, str, str]]
    meta: dict[str, Any] = field(default_factory=dict)


class GraphOfThoughts:
    def __init__(self, generate_fn: GenerateFn, *, branches: int = 3):
        self.generate_fn = generate_fn
        self.branches = max(2, branches)

    def run(self, goal: str) -> GoTResult:
        nodes: list[GoTNode] = []
        edges: list[tuple[str, str, str]] = []

        # generate independent thoughts
        for i in range(self.branches):
            text = self.generate_fn(
                f"Produce a distinct approach #{i+1} for: {goal}\nApproach:"
            ).strip()
            nid = f"t{i}"
            nodes.append(GoTNode(id=nid, text=text, score=len(text.split()) / 50.0))
            edges.append(("root", nid, "generate"))

        # aggregate
        bundle = "\n---\n".join(f"[{n.id}] {n.text}" for n in nodes)
        agg = self.generate_fn(
            f"Merge the best ideas from these approaches into one coherent plan.\n"
            f"Goal: {goal}\nApproaches:\n{bundle}\nMerged plan:"
        ).strip()
        nodes.append(GoTNode(id="agg", text=agg, score=0.8, kind="aggregate"))
        for n in nodes[:-1]:
            edges.append((n.id, "agg", "aggregate"))

        # refine
        refined = self.generate_fn(
            f"Refine and tighten this plan; remove contradictions.\n"
            f"Goal: {goal}\nPlan:\n{agg}\nRefined:"
        ).strip()
        nodes.append(GoTNode(id="refine", text=refined, score=0.95, kind="refine"))
        edges.append(("agg", "refine", "refine"))

        return GoTResult(
            final=refined or agg,
            nodes=nodes,
            edges=edges,
            meta={"branches": self.branches},
        )
