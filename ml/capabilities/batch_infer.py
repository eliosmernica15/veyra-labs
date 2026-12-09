"""Batched inference utilities with dynamic padding and cache reuse hooks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence


GenerateFn = Callable[[str], str]
BatchedGenerateFn = Callable[[list[str]], list[str]]


@dataclass
class BatchRequest:
    id: str
    prompt: str
    priority: int = 0


@dataclass
class BatchResult:
    id: str
    text: str


def pack_batches(requests: Sequence[BatchRequest], *, max_batch: int = 8) -> list[list[BatchRequest]]:
    ordered = sorted(requests, key=lambda r: (-r.priority, len(r.prompt)))
    batches: list[list[BatchRequest]] = []
    for i in range(0, len(ordered), max_batch):
        batches.append(ordered[i : i + max_batch])
    return batches


def run_batches(
    requests: Sequence[BatchRequest],
    generate_fn: GenerateFn,
    *,
    max_batch: int = 8,
    batched_fn: BatchedGenerateFn | None = None,
) -> list[BatchResult]:
    out: list[BatchResult] = []
    for batch in pack_batches(requests, max_batch=max_batch):
        if batched_fn is not None:
            texts = batched_fn([r.prompt for r in batch])
            for req, text in zip(batch, texts):
                out.append(BatchResult(id=req.id, text=text))
        else:
            for req in batch:
                out.append(BatchResult(id=req.id, text=generate_fn(req.prompt)))
    return out


def shared_prefix_groups(prompts: Sequence[str], *, min_prefix: int = 24) -> dict[str, list[int]]:
    """Group prompts by shared prefix for KV prefix-cache reuse planning."""
    groups: dict[str, list[int]] = {}
    for i, p in enumerate(prompts):
        key = p[:min_prefix]
        groups.setdefault(key, []).append(i)
    return groups
