"""Canonical catalog of frontier-style capabilities and their readiness."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class CapabilitySpec:
    id: str
    name: str
    status: str  # ready | protocol | stub | gated
    module: str
    notes: str


CAPABILITY_CATALOG: tuple[CapabilitySpec, ...] = (
    CapabilitySpec("chat", "Coherent chat", "ready", "ml.inference.advanced_chat", "Requires gate-passing checkpoint"),
    CapabilitySpec("reasoning", "Extended reasoning / CoT", "ready", "ml.reasoning.engine", "Self-consistency + critique"),
    CapabilitySpec("tools", "Tool / function calling", "protocol", "ml.inference.tool_calling", "Parse only; exec gated"),
    CapabilitySpec("rag", "Retrieval-augmented generation", "ready", "ml.retrieval.rag", "Local TF index"),
    CapabilitySpec("skills", "Skills / plugins runtime", "ready", "ml.capabilities.skills", "Load markdown+JSON skills"),
    CapabilitySpec("memory", "Long-term memory", "ready", "ml.capabilities.memory", "Episodic + semantic store"),
    CapabilitySpec("constitutional", "Constitutional self-check", "ready", "ml.capabilities.constitutional", "Principle critique pass"),
    CapabilitySpec("multi_agent", "Multi-agent debate", "ready", "ml.capabilities.multi_agent", "Proposer/critic/judge"),
    CapabilitySpec("speculative", "Speculative decoding", "ready", "ml.capabilities.speculative", "Draft+verify accelerate"),
    CapabilitySpec("vision", "Vision understanding", "stub", "ml.capabilities.multimodal", "Interface + adapters"),
    CapabilitySpec("audio", "Audio / voice", "stub", "ml.capabilities.multimodal", "Interface + adapters"),
    CapabilitySpec("computer_use", "Computer use", "protocol", "ml.capabilities.computer_use", "Action schema; gated"),
    CapabilitySpec("browser", "Browser use", "protocol", "ml.capabilities.computer_use", "Nav/click/type schema"),
    CapabilitySpec("code_interpreter", "Code interpreter", "protocol", "ml.capabilities.code_interpreter", "Sandbox protocol"),
    CapabilitySpec("web_search", "Web search", "protocol", "ml.capabilities.web_search", "Provider-agnostic"),
    CapabilitySpec("artifacts", "Artifacts / canvas", "ready", "ml.capabilities.artifacts", "Structured artifact blocks"),
    CapabilitySpec("structured_output", "JSON schema outputs", "ready", "ml.capabilities.structured_output", "Validate / repair"),
    CapabilitySpec("thinking_budget", "Adaptive thinking budget", "ready", "ml.capabilities.thinking_budget", "Token budget controller"),
    CapabilitySpec("prompt_cache", "Prompt / KV prefix cache", "ready", "ml.capabilities.prompt_cache", "In-process cache"),
    CapabilitySpec("safety", "Safety classifier", "ready", "ml.capabilities.safety", "Heuristic+policy filters"),
    CapabilitySpec("process_reward", "Process reward / step score", "ready", "ml.capabilities.process_reward", "Step quality signals"),
    CapabilitySpec("distillation", "Distillation helpers", "ready", "ml.capabilities.distillation", "Teacher→student pairs"),
    CapabilitySpec("frontier_eval", "Frontier eval harness", "ready", "ml.capabilities.frontier_eval", "Multi-suite scoring"),
    CapabilitySpec("parallel_tools", "Parallel tool calls", "ready", "ml.capabilities.parallel_tools", "Fan-out planner"),
    CapabilitySpec("context_manager", "Extended context packing", "ready", "ml.capabilities.context_manager", "Priority truncation"),
)


class CapabilityRegistry:
    def list(self) -> list[dict[str, Any]]:
        return [asdict(spec) for spec in CAPABILITY_CATALOG]

    def get(self, capability_id: str) -> CapabilitySpec | None:
        for spec in CAPABILITY_CATALOG:
            if spec.id == capability_id:
                return spec
        return None

    def ready_ids(self) -> list[str]:
        return [spec.id for spec in CAPABILITY_CATALOG if spec.status in {"ready", "protocol"}]

    def summary(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for spec in CAPABILITY_CATALOG:
            by_status[spec.status] = by_status.get(spec.status, 0) + 1
        return {
            "total": len(CAPABILITY_CATALOG),
            "by_status": by_status,
            "claim": (
                "Capability surface mirrors frontier assistants; "
                "model quality still requires trained coherent weights + data/compute."
            ),
            "autonomous_execution": False,
        }
