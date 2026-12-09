"""Lightweight world-model / simulator for plan evaluation before acting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

GenerateFn = Callable[[str], str]


@dataclass
class WorldState:
    facts: dict[str, Any] = field(default_factory=dict)
    history: list[str] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        return {"facts": dict(self.facts), "history": list(self.history)}


@dataclass
class SimStep:
    action: str
    predicted_obs: str
    state_after: dict[str, Any]
    risk: float


@dataclass
class SimulationResult:
    steps: list[SimStep]
    final_state: dict[str, Any]
    success_estimate: float
    meta: dict[str, Any] = field(default_factory=dict)


def _risk_heuristic(action: str, obs: str) -> float:
    blob = f"{action} {obs}".lower()
    risk = 0.1
    if any(k in blob for k in ("delete", "drop", "force", "sudo", "overwrite")):
        risk += 0.5
    if any(k in blob for k in ("error", "fail", "denied", "conflict")):
        risk += 0.2
    return min(1.0, risk)


class WorldModel:
    """Predictive sandbox: simulate action sequences without side effects."""

    def __init__(self, generate_fn: GenerateFn, *, max_steps: int = 5):
        self.generate_fn = generate_fn
        self.max_steps = max_steps

    def simulate(self, goal: str, actions: list[str], *, state: WorldState | None = None) -> SimulationResult:
        st = state or WorldState(facts={"goal": goal})
        steps: list[SimStep] = []
        for action in actions[: self.max_steps]:
            obs = self.generate_fn(
                f"Simulate the observation after this action in a careful sandbox.\n"
                f"Goal: {goal}\nState facts: {st.facts}\nAction: {action}\nObservation:"
            ).strip()
            st.history.append(action)
            st.facts[f"after:{len(st.history)}"] = obs[:200]
            risk = _risk_heuristic(action, obs)
            steps.append(SimStep(action=action, predicted_obs=obs, state_after=st.snapshot(), risk=risk))

        avg_risk = sum(s.risk for s in steps) / max(1, len(steps))
        success = max(0.0, 1.0 - avg_risk)
        if any("done" in s.predicted_obs.lower() or "success" in s.predicted_obs.lower() for s in steps):
            success = min(1.0, success + 0.15)
        return SimulationResult(
            steps=steps,
            final_state=st.snapshot(),
            success_estimate=round(success, 3),
            meta={"n_actions": len(steps), "avg_risk": round(avg_risk, 3)},
        )
