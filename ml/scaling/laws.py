#!/usr/bin/env python3
"""Scaling-law fitting (reconciled from PR #7 ASCEND-2, reimplemented
with a stdlib least-squares fit so it runs without numpy/scipy).

Power law: L(N) = a * N^(-b) + c, fit in log space without the offset
as a first approximation, with R^2 reported honestly. Projections are
labelled projections — never measured results.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class ScalingLawFit:
    coefficient: float
    exponent: float
    r_squared: float
    n_points: int
    law: str = "L(N) = a * N^(-b)  (offset-free approximation)"

    def predict(self, params: float) -> float:
        return self.coefficient * (params ** (-self.exponent))

    def to_dict(self) -> Dict[str, float]:
        return {"coefficient": self.coefficient, "exponent": self.exponent,
                "r_squared": self.r_squared, "n_points": self.n_points, "law": self.law}


def fit_power_law(param_counts: Sequence[float], losses: Sequence[float]) -> ScalingLawFit:
    pts = [(float(n), float(l)) for n, l in zip(param_counts, losses) if n > 0 and l > 0]
    if len(pts) < 3:
        raise ValueError("power-law fit needs at least 3 positive (params, loss) points")
    xs = [math.log(n) for n, _ in pts]
    ys = [math.log(l) for _, l in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        raise ValueError("parameter counts must vary")
    slope = sxy / sxx
    intercept = my - slope * mx
    # R^2 in log space
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return ScalingLawFit(coefficient=math.exp(intercept), exponent=-slope,
                         r_squared=max(0.0, r2), n_points=n)
