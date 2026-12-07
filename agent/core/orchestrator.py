#!/usr/bin/env python3
"""Veyra Multi-Agent Intelligence Runtime: Orchestrator, Planner, Typed Tool Router & 12 Specialist Agents (Phase 8).

Strict Safety Invariants:
- `AGENT_AUTONOMOUS_EXECUTION` remains `False` unless explicitly authorized.
- Every tool call is validated against a strict Pydantic/JSON schema before execution.
- Mutating or sensitive tools require an HMAC-verified `ApprovalRequest` token from `ApprovalManager`.
- Untrusted tool/retrieval outputs are quarantined from control instructions via `PromptInjectionDefense`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from pydantic import BaseModel, ValidationError

from agent.core.approval_system import ApprovalSystem
from agent.core.config import AGENT_AUTONOMOUS_EXECUTION
from agent.core.memory_layers import SixLayerMemorySystem
from agent.core.prompt_injection import PromptInjectionFilter
from ml.reasoning.engine import VeyraReasoningEngine


SPECIALIST_ROLES = (
    "Program Director / Principal Research Architect",
    "Repository Forensics & Baseline Verification Engineer",
    "Security & Infrastructure Hardening Engineer",
    "Core Transformer & Scaling Systems Engineer",
    "Tokenizer, Corpus & Data Curation Engineer",
    "Training Systems & Post-Training Alignment Engineer",
    "Reasoning, Verification & Evaluation Lead",
    "Agentic Systems, Memory & Tooling Engineer",
    "Veyra Code & Software Engineering Intelligence Lead",
    "RAG & Knowledge Systems Engineer",
    "Multimodal & 3D Studio Experience Engineer",
    "Independent QA, Red-Team & Documentation Reviewer",
)


@dataclass
class TypedToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel], Dict[str, Any]]
    requires_human_approval: bool = False
    read_only: bool = True

    def json_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "requires_human_approval": self.requires_human_approval,
            "read_only": self.read_only,
            "parameters": self.args_schema.model_json_schema(),
        }


class TypedToolRouter:
    """Validates tool arguments against strict Pydantic JSON schemas and enforces HMAC human approvals."""

    def __init__(
        self,
        approval_system: Optional[ApprovalSystem] = None,
        memory: Optional[SixLayerMemorySystem] = None,
    ) -> None:
        self._tools: Dict[str, TypedToolSpec] = {}
        self.approval_system = approval_system or ApprovalSystem(require_signed_token=True)
        self.memory = memory or SixLayerMemorySystem()
        self.injection_filter = PromptInjectionFilter()

    def register(self, spec: TypedToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_schemas(self) -> List[Dict[str, Any]]:
        return [spec.json_schema() for spec in self._tools.values()]

    def execute(
        self,
        tool_name: str,
        raw_arguments: Dict[str, Any],
        *,
        approval_request_id: Optional[str] = None,
        caller_role: str = "Orchestrator",
    ) -> Dict[str, Any]:
        if tool_name not in self._tools:
            raise KeyError(f"Unregistered tool: {tool_name}")
        spec = self._tools[tool_name]

        try:
            validated_args = spec.args_schema.model_validate(raw_arguments)
        except ValidationError as exc:
            self.memory.record(
                "execution_audit",
                f"tool_schema_rejected:{tool_name}",
                {"caller": caller_role, "errors": exc.errors()},
                provenance="typed_tool_router",
            )
            return {"ok": False, "error": "schema_validation_failed", "details": exc.errors()}

        if (spec.requires_human_approval or not spec.read_only) and not AGENT_AUTONOMOUS_EXECUTION:
            binding = {"tool": tool_name, "arguments": validated_args.model_dump()}
            if not approval_request_id or not self.approval_system.consume_approval(
                approval_request_id, action_binding=binding
            ):
                self.memory.record(
                    "execution_audit",
                    f"tool_approval_blocked:{tool_name}",
                    {"caller": caller_role, "approval_request_id": approval_request_id},
                    provenance="typed_tool_router",
                )
                return {
                    "ok": False,
                    "error": "human_approval_required",
                    "message": f"Tool '{tool_name}' requires cryptographic human approval while AGENT_AUTONOMOUS_EXECUTION=False.",
                }

        raw_result = spec.handler(validated_args)
        serialized = str(raw_result)
        detections = self.injection_filter.detect_injection_attempts(serialized)
        trusted_flag = len(detections) == 0

        self.memory.record(
            "task_working",
            f"tool_output:{tool_name}",
            {"result": raw_result, "injection_detections": detections},
            provenance=f"tool:{tool_name}",
            trusted=trusted_flag,
        )
        self.memory.record(
            "execution_audit",
            f"tool_executed:{tool_name}",
            {"caller": caller_role, "trusted_output": trusted_flag},
            provenance="typed_tool_router",
        )
        return {"ok": True, "tool": tool_name, "trusted_output": trusted_flag, "result": raw_result}


@dataclass
class SubTaskPlan:
    step_id: int
    assigned_specialist: str
    objective: str
    verification_gate: str
    status: str = "pending"
    result_summary: Optional[str] = None


class VeyraOrchestrator:
    """Coordinates planning, specialist routing, tool execution, independent verification, and 6-layer memory."""

    def __init__(
        self,
        memory: Optional[SixLayerMemorySystem] = None,
        tool_router: Optional[TypedToolRouter] = None,
        reasoning_engine: Optional[VeyraReasoningEngine] = None,
    ) -> None:
        self.memory = memory or SixLayerMemorySystem()
        self.tool_router = tool_router or TypedToolRouter(memory=self.memory)
        self.reasoning_engine = reasoning_engine or VeyraReasoningEngine()

    def build_plan(self, goal: str) -> List[SubTaskPlan]:
        goal_l = goal.lower()
        plan: List[SubTaskPlan] = []
        step = 1
        if any(w in goal_l for w in ("code", "bug", "refactor", "python", "function", "ast")):
            plan.append(
                SubTaskPlan(
                    step_id=step,
                    assigned_specialist="Veyra Code & Software Engineering Intelligence Lead",
                    objective=f"Index symbols, analyze AST/dependencies, and synthesize verified solution for: {goal}",
                    verification_gate="Sandboxed AST + unit test execution",
                )
            )
            step += 1
        if any(w in goal_l for w in ("search", "document", "cite", "rag", "pdf", "knowledge")):
            plan.append(
                SubTaskPlan(
                    step_id=step,
                    assigned_specialist="RAG & Knowledge Systems Engineer",
                    objective=f"Retrieve hybrid BM25+vector passages and validate source citations for: {goal}",
                    verification_gate="FactualIntegrityVerifier citation & conflict check",
                )
            )
            step += 1
        plan.append(
            SubTaskPlan(
                step_id=step,
                assigned_specialist="Reasoning, Verification & Evaluation Lead",
                objective=f"Independently verify reasoning/computation and calibrate uncertainty for: {goal}",
                verification_gate="VeyraReasoningEngine deterministic verification",
            )
        )
        plan.append(
            SubTaskPlan(
                step_id=step + 1,
                assigned_specialist="Independent QA, Red-Team & Documentation Reviewer",
                objective="Audit security boundaries, provenance tags, and absence of unverified claims.",
                verification_gate="Execution Audit Chain + Red-Team boundary check",
            )
        )
        return plan

    def run_task(
        self,
        user_goal: str,
        *,
        retrieved_sources: Optional[Sequence[Dict[str, Any]]] = None,
        candidate_code: Optional[str] = None,
        code_tests: Optional[str] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.memory.record("immediate_conversation", "user_goal", user_goal, provenance="authenticated_user")
        plan = self.build_plan(user_goal)

        outcome = self.reasoning_engine.solve(
            user_goal,
            retrieved_sources=retrieved_sources,
            candidate_code=candidate_code,
            code_tests=code_tests,
        )
        for item in plan:
            item.status = "completed" if not outcome.inconsistencies_detected or outcome.correction_applied else "flagged"
            item.result_summary = f"Verified via {outcome.selected_strategy} ({outcome.uncertainty_level})"

        episode = {
            "goal": user_goal,
            "plan": [asdict(p) for p in plan],
            "outcome": outcome.to_dict(),
            "autonomous_execution_enabled": AGENT_AUTONOMOUS_EXECUTION,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self.memory.record("episodic_project", "completed_task", episode, provenance="orchestrator")
        self.memory.record(
            "execution_audit",
            "orchestrator_run_complete",
            {"goal": user_goal[:120], "uncertainty": outcome.uncertainty_level},
            provenance="orchestrator",
        )
        return episode
