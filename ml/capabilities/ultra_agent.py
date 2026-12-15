"""Ultra agent stack — safety → adaptive compute → optional ensemble → provenance.

Execution remains proposal-only: tool/computer/code parses are returned, never executed
unless a higher-level gate explicitly enables them (AGENT_AUTONOMOUS_EXECUTION stays False).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ml.capabilities.adaptive_compute import AdaptiveComputeController, plan_compute
from ml.capabilities.artifacts import parse_artifacts
from ml.capabilities.code_interpreter import parse_code_cells, static_safety_scan
from ml.capabilities.computer_use import parse_computer_actions
from ml.capabilities.ensemble import StrategyEnsemble
from ml.capabilities.provenance import ProvenanceLog
from ml.capabilities.safety import classify
from ml.capabilities.web_search import parse_search_requests
from ml.inference.tool_calling import parse_tool_calls

GenerateFn = Callable[[str], str]


@dataclass
class UltraAgentResult:
    answer: str
    allowed: bool
    strategy: str
    confidence: float
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    computer_actions: list[dict[str, Any]] = field(default_factory=list)
    code_cells: list[dict[str, Any]] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    artifacts: list[dict[str, str]] = field(default_factory=list)
    safety: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class UltraAgent:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        provenance: ProvenanceLog | None = None,
        force_strategy: str | None = None,
        ensemble_on_hard: bool = True,
    ) -> None:
        self.generate_fn = generate_fn
        self.provenance = provenance or ProvenanceLog()
        self.force_strategy = force_strategy
        self.ensemble_on_hard = ensemble_on_hard

    def think(self, message: str) -> UltraAgentResult:
        self.provenance.record("ultra_agent_start", text=message[:400])
        safety = classify(message)
        if not safety.allowed:
            self.provenance.record("safety_block", category=safety.category)
            return UltraAgentResult(
                answer=safety.rewrite or "I can't help with that request.",
                allowed=False,
                strategy="safety_block",
                confidence=1.0,
                safety={"category": safety.category, "rationale": safety.rationale},
                meta={"provenance_hash": self.provenance.events[-1].event_hash},
            )

        plan = plan_compute(message)
        strategy = (self.force_strategy or plan.strategy).lower()

        if strategy in {"ensemble", "vote"} or (
            self.ensemble_on_hard and plan.difficulty == "hard" and not self.force_strategy
        ):
            ens = StrategyEnsemble(self.generate_fn).run(message)
            answer = ens.answer
            confidence = min(0.95, 0.55 + 0.4 * ens.vote_margin)
            strategy_name = f"ensemble:{ens.strategy}"
            detail = {"vote_margin": ens.vote_margin, "ensemble_meta": ens.meta}
        else:
            adapted = AdaptiveComputeController(self.generate_fn).run(message)
            answer = adapted.answer
            confidence = adapted.confidence
            strategy_name = adapted.plan.strategy
            detail = {"plan": adapted.plan.__dict__, "adaptive_meta": adapted.meta}

        tool_calls = [
            {"name": c.name, "arguments": c.arguments} for c in parse_tool_calls(answer)
        ]
        computer_actions = [
            {"action": a.action, "args": a.args} for a in parse_computer_actions(answer)
        ]
        code_cells = []
        for cell in parse_code_cells(answer):
            risks = static_safety_scan(cell.code)
            code_cells.append({"code": cell.code, "risks": risks, "executable": not risks})
        search_queries = [q.query for q in parse_search_requests(answer)]
        artifacts = [
            {"type": a.type, "title": a.title, "content": a.content} for a in parse_artifacts(answer)
        ]

        self.provenance.record(
            "ultra_agent_done",
            strategy=strategy_name,
            confidence=confidence,
            tools=len(tool_calls),
        )
        return UltraAgentResult(
            answer=answer,
            allowed=True,
            strategy=strategy_name,
            confidence=round(confidence, 4),
            tool_calls=tool_calls,
            computer_actions=computer_actions,
            code_cells=code_cells,
            search_queries=search_queries,
            artifacts=artifacts,
            safety={"category": safety.category, "rationale": safety.rationale},
            meta={
                **detail,
                "autonomous_execution": False,
                "provenance_hash": self.provenance.events[-1].event_hash,
                "algorithm": "ultra_agent",
            },
        )
