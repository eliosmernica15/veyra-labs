"""LoRA / adapter registry protocol for continual specialization."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json


@dataclass
class AdapterSpec:
    name: str
    rank: int = 8
    alpha: float = 16.0
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    path: str = ""
    domain: str = "general"
    active: bool = False


@dataclass
class AdapterBundle:
    base_model: str
    adapters: list[AdapterSpec] = field(default_factory=list)

    def activate(self, name: str) -> bool:
        found = False
        for a in self.adapters:
            a.active = a.name == name
            if a.active:
                found = True
        return found

    def active_adapter(self) -> AdapterSpec | None:
        for a in self.adapters:
            if a.active:
                return a
        return None

    def merge_plan(self, names: list[str], weights: list[float] | None = None) -> dict[str, Any]:
        weights = weights or [1.0] * len(names)
        if len(weights) != len(names):
            raise ValueError("weights must match names")
        selected = [a for a in self.adapters if a.name in names]
        return {
            "op": "linear_merge",
            "adapters": [a.name for a in selected],
            "weights": weights[: len(selected)],
            "note": "Protocol only — apply in training/inference runtime with real tensors.",
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "base_model": self.base_model,
            "adapters": [asdict(a) for a in self.adapters],
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AdapterBundle":
        data = json.loads(path.read_text(encoding="utf-8"))
        adapters = [AdapterSpec(**{**a, "target_modules": tuple(a.get("target_modules", []))}) for a in data.get("adapters", [])]
        return cls(base_model=data.get("base_model", "veyra"), adapters=adapters)


def estimate_lora_params(hidden: int, rank: int, n_layers: int, n_targets: int = 2) -> int:
    """Rough LoRA parameter count: 2 * hidden * rank per target per layer."""
    return 2 * hidden * rank * n_targets * n_layers
