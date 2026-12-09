"""Adaptive temperature / entropy control during decoding."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class EntropyPlan:
    temperature: float
    top_p: float
    top_k: int
    reason: str


def plan_sampling(
    *,
    difficulty: float,
    want_creative: bool = False,
    prior_entropy: float | None = None,
) -> EntropyPlan:
    """Map task difficulty and optional prior entropy to sampling knobs."""
    d = max(0.0, min(1.0, difficulty))
    if want_creative:
        temp = 0.9 + 0.3 * d
        top_p = 0.95
        top_k = 80
        reason = "creative"
    elif d < 0.3:
        temp = 0.2
        top_p = 0.8
        top_k = 20
        reason = "factual-low"
    elif d < 0.7:
        temp = 0.55
        top_p = 0.9
        top_k = 40
        reason = "balanced"
    else:
        temp = 0.35  # hard tasks: lower temp, more deliberate
        top_p = 0.85
        top_k = 30
        reason = "deliberate-hard"

    if prior_entropy is not None:
        # if previously too sharp, raise temp slightly; if too diffuse, lower
        if prior_entropy < 0.5:
            temp = min(1.3, temp + 0.1)
            reason += "+raise"
        elif prior_entropy > 3.0:
            temp = max(0.1, temp - 0.15)
            reason += "+sharpen"

    return EntropyPlan(temperature=round(temp, 3), top_p=top_p, top_k=top_k, reason=reason)


def softmax_entropy(logits: list[float], temperature: float = 1.0) -> float:
    if not logits:
        return 0.0
    t = max(1e-6, temperature)
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    z = sum(exps) or 1.0
    probs = [e / z for e in exps]
    return -sum(p * math.log(p) for p in probs if p > 0)
