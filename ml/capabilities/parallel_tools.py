"""Parallel tool-call fan-out planner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable

from ml.inference.tool_calling import ToolCall, parse_tool_calls


ToolHandler = Callable[[ToolCall], Any]


@dataclass
class ParallelToolResult:
    call: ToolCall
    ok: bool
    result: Any
    error: str | None = None


def plan_parallel(text: str) -> list[ToolCall]:
    return parse_tool_calls(text)


def execute_parallel(
    calls: list[ToolCall],
    handler: ToolHandler,
    *,
    max_workers: int = 4,
) -> list[ParallelToolResult]:
    """Run approved handlers concurrently. Caller must enforce approvals first."""
    if not calls:
        return []
    results: list[ParallelToolResult] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(handler, call): call for call in calls}
        for future in as_completed(futures):
            call = futures[future]
            try:
                result = future.result()
                results.append(ParallelToolResult(call=call, ok=True, result=result))
            except Exception as exc:  # noqa: BLE001 — collect per-tool failures
                results.append(ParallelToolResult(call=call, ok=False, result=None, error=str(exc)))
    # stable order by original call sequence
    order = {id(call): index for index, call in enumerate(calls)}
    results.sort(key=lambda item: order.get(id(item.call), 0))
    return results
