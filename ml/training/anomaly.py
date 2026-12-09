#!/usr/bin/env python3
"""Training anomaly detection (ASCEND-5 §13 Phase 2/3): NaN/Inf loss,
gradient explosions, and EOS collapse (the failure mode that hit the
early instruction-tuning runs, P(EOS)≈0.9999) are detected explicitly
instead of being discovered after wasted runs."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AnomalyMonitor:
    grad_norm_limit: float = 10.0
    eos_probability_limit: float = 0.99
    loss_spike_ratio: float = 5.0
    history: List[Dict[str, Any]] = field(default_factory=list)

    def check(self, *, step: int, loss: float, val_loss: Optional[float] = None,
              grad_norm: Optional[float] = None, eos_probability: Optional[float] = None) -> List[str]:
        alerts: List[str] = []
        if not math.isfinite(loss):
            alerts.append(f"step {step}: non-finite training loss ({loss})")
        if val_loss is not None and not math.isfinite(val_loss):
            alerts.append(f"step {step}: non-finite validation loss ({val_loss})")
        if grad_norm is not None and not math.isfinite(grad_norm):
            alerts.append(f"step {step}: non-finite gradient norm")
        elif grad_norm is not None and grad_norm > self.grad_norm_limit:
            alerts.append(f"step {step}: gradient norm {grad_norm:.2f} exceeds limit {self.grad_norm_limit}")
        if eos_probability is not None and eos_probability > self.eos_probability_limit:
            alerts.append(f"step {step}: EOS collapse risk — P(EOS)={eos_probability:.4f} "
                          f"> {self.eos_probability_limit} (check targets/masking)")
        finite_losses = [h["loss"] for h in self.history if math.isfinite(h["loss"])]
        if finite_losses and math.isfinite(loss):
            baseline = sum(finite_losses[-10:]) / len(finite_losses[-10:])
            if baseline > 0 and loss > baseline * self.loss_spike_ratio:
                alerts.append(f"step {step}: loss spike {loss:.3f} is {loss/baseline:.1f}x the recent baseline {baseline:.3f}")
        self.history.append({"step": step, "loss": float(loss),
                             "val_loss": val_loss, "grad_norm": grad_norm,
                             "eos_probability": eos_probability, "alerts": alerts})
        return alerts

    def summary(self) -> Dict[str, Any]:
        all_alerts = [a for h in self.history for a in h["alerts"]]
        return {"steps_monitored": len(self.history), "alert_count": len(all_alerts),
                "alerts": all_alerts}
