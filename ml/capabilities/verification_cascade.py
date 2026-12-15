"""Verification cascade — draft → claim extract → verify → revise → confidence gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class ClaimCheck:
    claim: str
    verdict: str  # support|refute|uncertain
    evidence: str


@dataclass
class VerificationCascadeResult:
    answer: str
    confidence: float
    claims: list[ClaimCheck] = field(default_factory=list)
    abstained: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


def _parse_claims(text: str, limit: int = 5) -> list[str]:
    claims: list[str] = []
    for line in text.splitlines():
        item = line.strip().lstrip("-*0123456789.").strip()
        if item:
            claims.append(item)
        if len(claims) >= limit:
            break
    return claims


def _verdict(text: str) -> str:
    low = text.lower()
    if "refute" in low or "false" in low or "incorrect" in low:
        return "refute"
    if "support" in low or "true" in low or "correct" in low:
        return "support"
    return "uncertain"


class VerificationCascade:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        max_claims: int = 4,
        abstain_below: float = 0.35,
    ) -> None:
        self.generate_fn = generate_fn
        self.max_claims = max(1, max_claims)
        self.abstain_below = abstain_below

    def run(self, question: str) -> VerificationCascadeResult:
        draft = self.generate_fn(
            f"Draft a careful answer.\nQuestion: {question}\nDraft:"
        ).strip()
        claim_blob = self.generate_fn(
            f"Extract up to {self.max_claims} atomic factual claims from the draft "
            f"(numbered list):\n{draft}\nClaims:"
        )
        claims = _parse_claims(claim_blob, self.max_claims) or [draft[:180]]
        checks: list[ClaimCheck] = []
        for claim in claims:
            evidence = self.generate_fn(
                f"Verify this claim against the question context. "
                f"Reply with SUPPORT/REFUTE/UNCERTAIN and one sentence.\n"
                f"Question: {question}\nClaim: {claim}\nVerdict:"
            ).strip()
            checks.append(ClaimCheck(claim=claim, verdict=_verdict(evidence), evidence=evidence))

        support = sum(1 for c in checks if c.verdict == "support")
        refute = sum(1 for c in checks if c.verdict == "refute")
        total = max(1, len(checks))
        confidence = max(0.0, min(1.0, (support + 0.4 * (total - support - refute)) / total - 0.15 * refute))

        revised = draft
        if refute or confidence < 0.7:
            critique = "\n".join(f"- [{c.verdict}] {c.claim}: {c.evidence}" for c in checks)
            revised = self.generate_fn(
                f"Revise the answer using verification results. Remove unsupported claims.\n"
                f"Question: {question}\nDraft:\n{draft}\nChecks:\n{critique}\nRevised:"
            ).strip() or draft

        abstained = confidence < self.abstain_below
        answer = (
            "I'm not confident enough in a verified answer yet. "
            f"Partial draft: {revised[:400]}"
            if abstained
            else revised
        )
        return VerificationCascadeResult(
            answer=answer,
            confidence=round(confidence, 4),
            claims=checks,
            abstained=abstained,
            meta={
                "algorithm": "verification_cascade",
                "support": support,
                "refute": refute,
                "claims": total,
            },
        )
