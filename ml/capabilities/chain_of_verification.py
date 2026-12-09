"""Chain-of-Verification (CoVe) — draft, ask verifying questions, revise."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class VerificationItem:
    question: str
    answer: str
    consistent: bool


@dataclass
class CoVeResult:
    draft: str
    verifications: list[VerificationItem] = field(default_factory=list)
    revised: str = ""
    confidence: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


def _extract_questions(text: str, limit: int = 4) -> list[str]:
    lines = [ln.strip("-• \t") for ln in text.splitlines() if ln.strip()]
    qs = [ln for ln in lines if "?" in ln]
    if not qs:
        # fallback: split sentences ending with ?
        qs = re.findall(r"[^.!\n]*\?", text)
    return [q.strip() for q in qs if q.strip()][:limit]


def _consistency(draft: str, qa: str) -> bool:
    """Loose consistency: overlapping content words or explicit yes/agree."""
    d = draft.lower()
    a = qa.lower()
    if any(x in a for x in ("contradict", "incorrect", "false", "wrong", "no,")):
        return False
    words = [w for w in re.findall(r"[a-z0-9]{4,}", a) if w not in {"this", "that", "with", "from"}]
    if not words:
        return True
    hits = sum(1 for w in words if w in d)
    return hits >= max(1, len(words) // 4)


class ChainOfVerification:
    def __init__(self, generate_fn: GenerateFn, *, max_questions: int = 4):
        self.generate_fn = generate_fn
        self.max_questions = max_questions

    def run(self, query: str) -> CoVeResult:
        draft = self.generate_fn(
            f"Answer carefully and factually.\nQuestion: {query}\nAnswer:"
        ).strip()
        q_prompt = (
            f"Generate {self.max_questions} short verification questions that would "
            f"catch factual errors in this draft answer.\n"
            f"Original question: {query}\nDraft:\n{draft}\nQuestions:"
        )
        q_text = self.generate_fn(q_prompt)
        questions = _extract_questions(q_text, limit=self.max_questions)
        if not questions:
            questions = [
                f"What is the key claim in the answer to: {query}?",
                "Are any numbers or names likely wrong?",
            ]

        items: list[VerificationItem] = []
        for q in questions:
            ans = self.generate_fn(
                f"Using only known facts, answer this verification question.\n"
                f"Context draft:\n{draft}\nVerification question: {q}\nAnswer:"
            ).strip()
            items.append(VerificationItem(question=q, answer=ans, consistent=_consistency(draft, ans)))

        consistent_ratio = sum(1 for i in items if i.consistent) / max(1, len(items))
        if consistent_ratio < 0.75:
            critique = "\n".join(
                f"- Q: {i.question}\n  A: {i.answer}" for i in items if not i.consistent
            )
            revised = self.generate_fn(
                f"Revise the draft to fix inconsistencies found by verification.\n"
                f"Question: {query}\nDraft:\n{draft}\nIssues:\n{critique}\nRevised answer:"
            ).strip()
        else:
            revised = draft

        return CoVeResult(
            draft=draft,
            verifications=items,
            revised=revised,
            confidence=round(consistent_ratio, 3),
            meta={"questions": len(items), "revised": revised != draft},
        )
