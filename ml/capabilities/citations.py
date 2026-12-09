"""Grounded generation with span-level citation tracking."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class SourceSpan:
    doc_id: str
    text: str
    start: int = 0
    end: int = 0
    score: float = 0.0


@dataclass
class Citation:
    claim: str
    sources: list[SourceSpan] = field(default_factory=list)
    supported: bool = False


@dataclass
class GroundedAnswer:
    answer: str
    citations: list[Citation]
    coverage: float
    meta: dict[str, Any] = field(default_factory=dict)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _overlap(a: str, b: str) -> float:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def ground_answer(
    answer: str,
    sources: Sequence[SourceSpan],
    *,
    min_overlap: float = 0.18,
) -> GroundedAnswer:
    citations: list[Citation] = []
    supported = 0
    claims = _sentences(answer)
    for claim in claims:
        ranked = sorted(
            sources,
            key=lambda s: _overlap(claim, s.text),
            reverse=True,
        )
        top = []
        for src in ranked[:3]:
            ov = _overlap(claim, src.text)
            if ov >= min_overlap:
                top.append(
                    SourceSpan(
                        doc_id=src.doc_id,
                        text=src.text,
                        start=src.start,
                        end=src.end,
                        score=ov,
                    )
                )
        ok = bool(top)
        if ok:
            supported += 1
        citations.append(Citation(claim=claim, sources=top, supported=ok))

    coverage = supported / max(1, len(claims))
    # rewrite answer with citation markers for supported claims
    rendered_parts = []
    for i, c in enumerate(citations, start=1):
        if c.supported and c.sources:
            ids = ",".join(sorted({s.doc_id for s in c.sources}))
            rendered_parts.append(f"{c.claim} [{ids}]")
        else:
            rendered_parts.append(c.claim)
    return GroundedAnswer(
        answer=" ".join(rendered_parts),
        citations=citations,
        coverage=round(coverage, 3),
        meta={"claims": len(claims), "supported": supported},
    )


def format_bibliography(sources: Sequence[SourceSpan]) -> str:
    lines = []
    seen = set()
    for s in sources:
        if s.doc_id in seen:
            continue
        seen.add(s.doc_id)
        snippet = s.text[:120].replace("\n", " ")
        lines.append(f"- {s.doc_id}: {snippet}")
    return "\n".join(lines)
