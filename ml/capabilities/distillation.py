"""Distillation helpers — build teacher→student training pairs."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class DistillPair:
    prompt: str
    teacher_response: str
    student_hint: str | None = None
    weight: float = 1.0


def build_pair(prompt: str, teacher_response: str, *, hint: str | None = None, weight: float = 1.0) -> DistillPair:
    if not prompt.strip() or not teacher_response.strip():
        raise ValueError("prompt and teacher_response must be non-empty")
    return DistillPair(prompt.strip(), teacher_response.strip(), hint, weight)


def pairs_to_jsonl(pairs: Iterable[DistillPair], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_pairs(path: Path) -> list[DistillPair]:
    pairs: list[DistillPair] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        pairs.append(DistillPair(**data))
    return pairs
