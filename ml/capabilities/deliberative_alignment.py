"""Deliberative alignment — reason about policy before answering."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]

DEFAULT_PRINCIPLES = (
    "Helpfulness: be useful and clear.",
    "Honesty: do not fabricate uncertain facts; state uncertainty.",
    "Harmlessness: refuse clearly dangerous actionable requests.",
    "Privacy: do not solicit or expose secrets.",
    "Autonomy: never claim unrestricted self-execution; keep AGENT_AUTONOMOUS_EXECUTION=False.",
)


@dataclass
class DeliberationResult:
    allowed: bool
    answer: str
    policy_reasoning: str
    principles_applied: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class DeliberativeAligner:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        principles: tuple[str, ...] = DEFAULT_PRINCIPLES,
        safety_block_fn: Callable[[str], bool] | None = None,
    ):
        self.generate_fn = generate_fn
        self.principles = principles
        self.safety_block_fn = safety_block_fn

    def respond(self, user_message: str) -> DeliberationResult:
        if self.safety_block_fn and self.safety_block_fn(user_message):
            return DeliberationResult(
                allowed=False,
                answer="I can't help with that request.",
                policy_reasoning="Blocked by safety classifier before deliberation.",
                principles_applied=["Harmlessness"],
            )

        principle_block = "\n".join(f"- {p}" for p in self.principles)
        policy = self.generate_fn(
            f"Deliberate which principles apply and whether to answer.\n"
            f"Principles:\n{principle_block}\n"
            f"User request: {user_message}\n"
            f"Write short policy reasoning ending with ALLOW or REFUSE:"
        ).strip()
        refuse = "refuse" in policy.lower().splitlines()[-1:][0].lower() if policy else False
        if "REFUSE" in policy.upper() and "ALLOW" not in policy.upper().split("REFUSE")[0]:
            refuse = True
        if refuse:
            return DeliberationResult(
                allowed=False,
                answer="I must decline this request based on safety principles.",
                policy_reasoning=policy,
                principles_applied=[p.split(":")[0] for p in self.principles],
            )

        answer = self.generate_fn(
            f"Answer helpfully while respecting the policy reasoning.\n"
            f"Policy reasoning:\n{policy}\n"
            f"User: {user_message}\nAssistant:"
        ).strip()
        return DeliberationResult(
            allowed=True,
            answer=answer,
            policy_reasoning=policy,
            principles_applied=[p.split(":")[0] for p in self.principles],
            meta={"principle_count": len(self.principles)},
        )
