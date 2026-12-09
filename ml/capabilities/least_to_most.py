"""Least-to-Most prompting — decompose then solve subproblems in order."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class LTMResult:
    subproblems: list[str]
    partials: list[str]
    final: str
    meta: dict[str, Any] = field(default_factory=dict)


def _parse_subproblems(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    items = []
    for ln in lines:
        m = re.match(r"^(?:\d+[.)]\s*|[-*]\s+)(.+)$", ln)
        items.append(m.group(1).strip() if m else ln)
    # dedupe while preserving order
    out: list[str] = []
    seen = set()
    for it in items:
        key = it.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out[:8]


class LeastToMost:
    def __init__(self, generate_fn: GenerateFn):
        self.generate_fn = generate_fn

    def run(self, problem: str) -> LTMResult:
        decomp = self.generate_fn(
            f"Decompose this problem into ordered simpler subproblems "
            f"(least to most complex). List them numbered.\nProblem: {problem}\nSubproblems:"
        )
        subs = _parse_subproblems(decomp)
        if not subs:
            subs = [problem]

        partials: list[str] = []
        context = ""
        for i, sub in enumerate(subs, start=1):
            ans = self.generate_fn(
                f"Solve subproblem {i}/{len(subs)} using prior solutions.\n"
                f"Original: {problem}\nPrior:\n{context}\nSubproblem: {sub}\nSolution:"
            ).strip()
            partials.append(ans)
            context += f"\nQ{i}: {sub}\nA{i}: {ans}"

        final = self.generate_fn(
            f"Combine sub-solutions into a final answer.\n"
            f"Problem: {problem}\nSub-solutions:{context}\nFinal answer:"
        ).strip()
        return LTMResult(
            subproblems=subs,
            partials=partials,
            final=final or (partials[-1] if partials else ""),
            meta={"n_subproblems": len(subs)},
        )
