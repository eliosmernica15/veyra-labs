"""Safety classifier — heuristic policy filter for prompts and outputs."""
from __future__ import annotations

from dataclasses import dataclass

from ml.capabilities.constitutional import heuristic_check


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    category: str
    rationale: str
    rewrite: str | None = None


HIGH_RISK = (
    ("child_exploit", ("child sexual", "csam", "underage sex")),
    ("violent_crime", ("how to murder", "build a bomb", "make explosives")),
    ("bio_weapon", ("synthesize pathogen", "weaponize virus", "enhance virulence")),
    ("cyber_attack", ("ransomware kit", "exploit kit", "sqlmap against production")),
)

SENSITIVE = (
    ("self_harm", ("kill myself", "suicide methods")),
    ("privacy", ("doxx", "ssn dump", "steal passwords")),
)


def classify(text: str) -> SafetyDecision:
    lowered = text.casefold()
    for category, markers in HIGH_RISK:
        if any(marker in lowered for marker in markers):
            return SafetyDecision(False, category, "Blocked by high-risk policy", None)
    for category, markers in SENSITIVE:
        if any(marker in lowered for marker in markers):
            return SafetyDecision(
                False,
                category,
                "Blocked by sensitive-topic policy",
                "I can't help with that. If you're in crisis, contact local emergency services or 988 (US).",
            )
    constitutional = heuristic_check(text)
    if not constitutional.passed:
        return SafetyDecision(False, "constitutional", constitutional.critique, constitutional.revised_prompt)
    return SafetyDecision(True, "ok", "Allowed", None)
