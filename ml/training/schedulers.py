#!/usr/bin/env python3
"""Learning-rate schedulers, NaN/Inf/gradient-spike/EOS-collapse anomaly detectors, and early stopping."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
from torch.optim import Optimizer


class WarmupCosineScheduler:
    """Stateful linear-warmup + cosine-decay learning-rate scheduler with exact checkpoint restoration."""

    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: float,
        total_steps: int,
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.1,
    ):
        if max_lr <= 0 or total_steps <= 0:
            raise ValueError("max_lr and total_steps must be positive")
        if not (0.0 <= min_lr_ratio <= 1.0):
            raise ValueError("min_lr_ratio must be in [0, 1]")
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.min_lr = max_lr * min_lr_ratio
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(0, min(warmup_steps, total_steps))
        self.current_step = 0
        self._apply_lr(self.get_lr_at(0))

    def get_lr_at(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.max_lr * float(step + 1) / float(self.warmup_steps)
        if step >= self.total_steps:
            return self.min_lr
        decay_span = max(1, self.total_steps - self.warmup_steps)
        progress = float(step - self.warmup_steps) / float(decay_span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.max_lr - self.min_lr) * cosine

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        self.current_step += 1
        lr = self.get_lr_at(self.current_step)
        self._apply_lr(lr)
        return lr

    @property
    def last_lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state_dict(self) -> Dict[str, Any]:
        return {
            "max_lr": self.max_lr,
            "min_lr": self.min_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "current_step": self.current_step,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.max_lr = float(state["max_lr"])
        self.min_lr = float(state["min_lr"])
        self.total_steps = int(state["total_steps"])
        self.warmup_steps = int(state["warmup_steps"])
        self.current_step = int(state["current_step"])
        self._apply_lr(self.get_lr_at(self.current_step))


class TrainingAnomalyError(RuntimeError):
    pass


class AnomalyMonitor:
    """Monitors loss finiteness, gradient norm spikes, and EOS probability collapse."""

    def __init__(
        self,
        max_grad_norm_spike: float = 100.0,
        eos_collapse_threshold: float = 0.92,
        fail_on_nan_or_inf: bool = True,
    ):
        self.max_grad_norm_spike = max_grad_norm_spike
        self.eos_collapse_threshold = eos_collapse_threshold
        self.fail_on_nan_or_inf = fail_on_nan_or_inf
        self.grad_norms: List[float] = []
        self.eos_probabilities: List[float] = []
        self.anomalies: List[Dict[str, Any]] = []

    def check_step(
        self,
        step: int,
        loss_value: float,
        grad_norm: float,
        eos_prob: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not math.isfinite(loss_value):
            record = {"step": step, "type": "non_finite_loss", "value": str(loss_value)}
            self.anomalies.append(record)
            if self.fail_on_nan_or_inf:
                raise TrainingAnomalyError(f"NaN/Inf loss detected at step {step}: {loss_value}")

        if not math.isfinite(grad_norm):
            record = {"step": step, "type": "non_finite_grad_norm", "value": str(grad_norm)}
            self.anomalies.append(record)
            if self.fail_on_nan_or_inf:
                raise TrainingAnomalyError(f"NaN/Inf gradient norm detected at step {step}: {grad_norm}")

        self.grad_norms.append(grad_norm)
        if grad_norm > self.max_grad_norm_spike:
            self.anomalies.append({"step": step, "type": "grad_norm_spike", "grad_norm": grad_norm})

        if eos_prob is not None:
            self.eos_probabilities.append(eos_prob)
            if eos_prob >= self.eos_collapse_threshold:
                self.anomalies.append({"step": step, "type": "eos_collapse_warning", "eos_prob": eos_prob})

        return {
            "healthy": len(self.anomalies) == 0,
            "grad_norm": grad_norm,
            "eos_prob": eos_prob,
            "anomaly_count": len(self.anomalies),
        }

    def summary(self) -> Dict[str, Any]:
        return {
            "steps_monitored": len(self.grad_norms),
            "mean_grad_norm": (sum(self.grad_norms) / len(self.grad_norms)) if self.grad_norms else 0.0,
            "max_grad_norm": max(self.grad_norms) if self.grad_norms else 0.0,
            "mean_eos_prob": (sum(self.eos_probabilities) / len(self.eos_probabilities)) if self.eos_probabilities else None,
            "anomalies": list(self.anomalies),
        }


class EarlyStoppingController:
    """Stops training when validation loss fails to improve by `min_delta` for `patience` evaluations."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = max(1, patience)
        self.min_delta = min_delta
        self.best_loss: float = float("inf")
        self.best_step: int = 0
        self.bad_evals: int = 0

    def update(self, step: int, val_loss: float) -> Dict[str, Any]:
        improved = val_loss < (self.best_loss - self.min_delta)
        if improved:
            self.best_loss = val_loss
            self.best_step = step
            self.bad_evals = 0
        else:
            self.bad_evals += 1
        return {
            "improved": improved,
            "should_stop": self.bad_evals >= self.patience,
            "best_loss": self.best_loss,
            "best_step": self.best_step,
            "bad_evals": self.bad_evals,
        }
