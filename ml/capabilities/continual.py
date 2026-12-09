"""Continual learning curriculum and replay buffer protocol."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable
import random


@dataclass
class Experience:
    prompt: str
    response: str
    task: str = "general"
    score: float = 0.5


@dataclass
class ReplayBuffer:
    capacity: int = 10_000
    items: list[Experience] = field(default_factory=list)

    def add(self, exp: Experience) -> None:
        self.items.append(exp)
        if len(self.items) > self.capacity:
            # drop lowest-score oldest first
            self.items.sort(key=lambda e: e.score)
            self.items = self.items[-self.capacity :]

    def sample(self, k: int, *, seed: int = 0) -> list[Experience]:
        if not self.items:
            return []
        rng = random.Random(seed)
        k = min(k, len(self.items))
        return rng.sample(self.items, k)


@dataclass
class CurriculumStage:
    name: str
    min_score: float
    tasks: tuple[str, ...]
    max_tokens: int = 512


DEFAULT_CURRICULUM: tuple[CurriculumStage, ...] = (
    CurriculumStage("foundations", 0.0, ("chat", "copy", "format"), 256),
    CurriculumStage("reasoning", 0.45, ("math", "logic", "cot"), 512),
    CurriculumStage("tools", 0.6, ("react", "code", "rag"), 768),
    CurriculumStage("frontier", 0.75, ("multi_agent", "long_context", "safety"), 1024),
)


def select_stage(avg_score: float, curriculum: Iterable[CurriculumStage] = DEFAULT_CURRICULUM) -> CurriculumStage:
    chosen = list(curriculum)[0]
    for stage in curriculum:
        if avg_score >= stage.min_score:
            chosen = stage
    return chosen


def mix_batch(
    buffer: ReplayBuffer,
    fresh: list[Experience],
    *,
    replay_ratio: float = 0.3,
    batch_size: int = 16,
    seed: int = 0,
) -> list[Experience]:
    n_replay = int(batch_size * replay_ratio)
    n_fresh = batch_size - n_replay
    replay = buffer.sample(n_replay, seed=seed)
    fresh_part = fresh[:n_fresh]
    out = replay + fresh_part
    rng = random.Random(seed + 1)
    rng.shuffle(out)
    return out


def ewc_penalty(importance: dict[str, float], delta: dict[str, float], lam: float = 0.4) -> float:
    """Elastic Weight Consolidation style quadratic penalty (protocol)."""
    total = 0.0
    for k, imp in importance.items():
        d = delta.get(k, 0.0)
        total += imp * (d ** 2)
    return lam * total
