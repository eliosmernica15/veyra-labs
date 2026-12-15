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
    # Ultra / Opus-Fable-class extensions
    CapabilitySpec("tree_of_thoughts", "Tree-of-Thoughts search", "ready", "ml.capabilities.tree_of_thoughts", "Beam branch/prune"),
    CapabilitySpec("graph_of_thoughts", "Graph-of-Thoughts", "ready", "ml.capabilities.graph_of_thoughts", "Aggregate+refine graph"),
    CapabilitySpec("chain_of_verification", "Chain-of-Verification", "ready", "ml.capabilities.chain_of_verification", "Draft→verify→revise"),
    CapabilitySpec("reflexion", "Reflexion loop", "ready", "ml.capabilities.reflexion", "Act-critique-retry"),
    CapabilitySpec("lats", "Language Agent Tree Search", "ready", "ml.capabilities.lats", "MCTS-style planning"),
    CapabilitySpec("least_to_most", "Least-to-Most prompting", "ready", "ml.capabilities.least_to_most", "Ordered subproblems"),
    CapabilitySpec("model_router", "Model cascade router", "ready", "ml.capabilities.model_router", "Draft→standard→deep"),
    CapabilitySpec("calibration", "Uncertainty calibration", "ready", "ml.capabilities.calibration", "Agreement+ECE+abstain"),
    CapabilitySpec("ensemble", "Strategy ensemble voting", "ready", "ml.capabilities.ensemble", "Multi-strategy vote"),
    CapabilitySpec("deliberative_alignment", "Deliberative alignment", "ready", "ml.capabilities.deliberative_alignment", "Policy-before-answer"),
    CapabilitySpec("citations", "Grounded citations", "ready", "ml.capabilities.citations", "Span-level support"),
    CapabilitySpec("adapters", "LoRA adapter registry", "protocol", "ml.capabilities.adapters", "Specialize/merge plan"),
    CapabilitySpec("compaction", "Context compaction", "ready", "ml.capabilities.compaction", "Long-session summary"),
    CapabilitySpec("tool_schema", "Tool schema validation", "ready", "ml.capabilities.tool_schema", "Strict JSON args"),
    CapabilitySpec("provenance", "Provenance audit log", "ready", "ml.capabilities.provenance", "Hash-chained events"),
    CapabilitySpec("entropy_control", "Adaptive entropy sampling", "ready", "ml.capabilities.entropy_control", "Temp/top-p planner"),
    CapabilitySpec("streaming_tools", "Streaming mid-flight tools", "ready", "ml.capabilities.streaming_tools", "SSE tool events"),
    CapabilitySpec("world_model", "World-model simulator", "ready", "ml.capabilities.world_model", "Plan before act"),
    CapabilitySpec("meta_prompting", "Meta-prompting", "ready", "ml.capabilities.meta_prompting", "Self-designed system prompts"),
    CapabilitySpec("watermark", "Generation watermarking", "protocol", "ml.capabilities.watermark", "Soft greenlist score"),
    CapabilitySpec("continual", "Continual learning curriculum", "ready", "ml.capabilities.continual", "Replay+EWC protocol"),
    CapabilitySpec("batch_infer", "Batched inference", "ready", "ml.capabilities.batch_infer", "Priority packing"),
    CapabilitySpec("kv_quant", "KV-cache quantization", "protocol", "ml.capabilities.kv_quant", "Long-context memory plan"),
    # Ultra agent algorithms (search + verification + adaptive compute)
    CapabilitySpec("mcts_self_consistency", "MCTS self-consistency", "ready", "ml.capabilities.mcts_self_consistency", "Tree search + leaf voting"),
    CapabilitySpec("self_refine", "Self-refine loop", "ready", "ml.capabilities.self_refine", "Critique→revise until plateau"),
    CapabilitySpec("htn_planner", "HTN planner", "ready", "ml.capabilities.htn_planner", "Hierarchical decompose/solve"),
    CapabilitySpec("verification_cascade", "Verification cascade", "ready", "ml.capabilities.verification_cascade", "Claim extract→verify→gate"),
    CapabilitySpec("adaptive_compute", "Adaptive compute", "ready", "ml.capabilities.adaptive_compute", "Spend search only when uncertain"),
    CapabilitySpec("ultra_agent", "Ultra agent stack", "ready", "ml.capabilities.ultra_agent", "Safety→adaptive→ensemble→proposals"),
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
            "tier": "opus-fable-class-surface",
        }
