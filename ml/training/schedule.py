#!/usr/bin/env python3
"""Learning-rate scheduling: linear warmup + cosine decay.

The legacy loop used a fixed LR for the whole run; warmup+cosine is the
standard recipe that prevents early divergence and late-run noise.
"""
from __future__ import annotations

import math
from typing import Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine_lambda(step: int, *, warmup_steps: int, total_steps: int,
                         min_lr_ratio: float = 0.1) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def make_scheduler(optimizer: Optimizer, *, warmup_steps: int, total_steps: int,
                   min_lr_ratio: float = 0.1) -> LambdaLR:
    fn = lambda step: warmup_cosine_lambda(  # noqa: E731
        step, warmup_steps=warmup_steps, total_steps=total_steps, min_lr_ratio=min_lr_ratio)
    return LambdaLR(optimizer, lr_lambda=fn)


def recommended_warmup(total_steps: int, ratio: float = 0.03) -> int:
    return max(0, int(total_steps * ratio))
