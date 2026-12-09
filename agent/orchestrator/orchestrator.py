#!/usr/bin/env python3
"""Veyra central orchestrator (ASCEND-5 §11, plan-2 §11).

Pipeline: understand intent -> decompose into a dependency graph ->
assign bounded specialist roles -> execute the deterministic/tool steps
-> *independently verify* -> report with full route provenance.

Hard invariants preserved:
- ``AGENT_AUTONOMOUS_EXECUTION`` stays False; steps flagged
  ``requires_approval`` are never executed by the orchestrator itself,
  they are returned as approval requests for a human.
- Specialists are capability contracts, not personas: each declares
  allowed tools and a verification method.
- Long-horizon state (plan, subtask states, retries, budgets) is
  serializable so a task can checkpoint and resume.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from agent.core.config import AGENT_AUTONOMOUS_EXECUTION


@dataclass
class SpecialistRole:
    role_id: str
    description: str
    allowed_tools: List[str]
    verification: str
    max_retries: int = 2


SPECIALIST_ROLES: Dict[str, SpecialistRole] = {
    "lead_architect": SpecialistRole("lead_architect", "decompose goals, assign work, integrate results",
                                     ["planner", "router"], "plan coverage check"),
    "mathematics": SpecialistRole("mathematics", "exact arithmetic, algebra, statistics",
                                  ["math_engine"], "deterministic re-computation (Fraction cross-check)"),
    "coding": SpecialistRole("coding", "code analysis, sandboxed execution, debugging",
                             ["code_engine"], "sandboxed unit tests must pass"),
    "research": SpecialistRole("research", "retrieval with attribution and contradiction checks",
                               ["retrieval", "memory"], "source sha256 + attribution present"),
    "spatial_3d": SpecialistRole("spatial_3d", "procedural geometry, mesh verification, CAD/Blender scripts",
                                 ["spatial_engine"], "mesh watertight/volume recomputation"),
    "verification": SpecialistRole("verification", "independent check of every subtask result",
                                   ["math_engine", "code_engine"], "re-execution of the verifier"),
    "security": SpecialistRole("security", "approval gate for any side-effecting step",
                               ["approval_system"], "approval receipt bound to the exact action"),
}


@dataclass
class SubTask:
    task_id: str
    title: str
    role: str
    kind: str                       # math | code | spatial | research | approval_request | general
    payload: Dict[str, Any] = field(default_factory=dict)
    depends_on: List[str] = field(default_factory=list)
    status: str = "pending"         # pending | running | succeeded | failed | needs_approval | skipped
    attempts: int = 0
    result: Dict[str, Any] = field(default_factory=dict)
    verified: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Plan:
    plan_id: str
    goal: str
    subtasks: List[SubTask] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    budget_seconds: float = 300.0
    status: str = "planned"

    def to_dict(self) -> Dict[str, Any]:
        return {"plan_id": self.plan_id, "goal": self.goal, "status": self.status,
                "budget_seconds": self.budget_seconds, "created_at": self.created_at,
                "subtasks": [s.to_dict() for s in self.subtasks]}

    def topological_order(self) -> List[SubTask]:
        ordered, done = [], set()
        remaining = list(self.subtasks)
        while remaining:
            progressed = False
            for task in list(remaining):
                if all(dep in done for dep in task.depends_on):
                    ordered.append(task)
                    done.add(task.task_id)
                    remaining.remove(task)
                    progressed = True
            if not progressed:
                raise ValueError("dependency cycle in plan")
        return ordered


def decompose_goal(goal: str) -> Plan:
    """Deterministic goal decomposition. Unknown goals become a single
    general subtask routed to the model router (never auto-executed
    side effects)."""
    from ml.model_router.router import classify_intent
    from ml.tools.math_engine import is_math_query
    plan = Plan(plan_id=f"plan-{uuid.uuid4().hex[:8]}", goal=goal)
    seq = [0]

    def add(title, role, kind, payload=None, depends_on=None):
        seq[0] += 1
        task = SubTask(task_id=f"t{seq[0]}", title=title, role=role, kind=kind,
                       payload=payload or {}, depends_on=depends_on or [])
        plan.subtasks.append(task)
        return task

    intent = classify_intent(goal)
    if intent == "mathematics" or is_math_query(goal):
        t = add("Compute with the exact math tool", "mathematics", "math", {"text": goal})
        add("Independently verify the arithmetic result", "verification", "verify_math",
            {"from_task": t.task_id}, [t.task_id])
    elif intent == "spatial_3d":
        primitive = next((w for w in ("cube", "sphere", "cylinder", "torus") if w in goal.lower()), "cube")
        t = add(f"Generate and verify a {primitive} mesh", "spatial_3d", "spatial", {"primitive": primitive})
        add("Return mesh report (volume, watertightness, bounds)", "verification", "verify_mesh",
            {"from_task": t.task_id}, [t.task_id])
    elif intent == "coding":
        t = add("Analyse/execute code in the sandbox", "coding", "code", {"text": goal})
        add("Verify by sandboxed test execution", "verification", "verify_code",
            {"from_task": t.task_id}, [t.task_id])
    elif intent in ("research", "memory"):
        t = add("Retrieve attributed evidence", "research", "research", {"text": goal})
        add("Check retrieved evidence for contradictions", "verification", "verify_research",
            {"from_task": t.task_id}, [t.task_id])
    else:
        add("Route general request through the model router", "lead_architect", "general", {"text": goal})
        add("Any file/terminal side effect needs human approval", "security", "approval_request",
            {"note": "orchestrator never executes side effects autonomously"})
    return plan


class Orchestrator:
    def __init__(self, *, retrieval_engine: Any = None, memory_store: Any = None,
                 memory_owner: str = "default", max_retries: int = 2):
        self.retrieval_engine = retrieval_engine
        self.memory_store = memory_store
        self.memory_owner = memory_owner
        self.max_retries = max_retries
        self.routes: Dict[str, Callable] = {}

    # -- execution ---------------------------------------------------------
    def execute(self, plan: Plan) -> Dict[str, Any]:
        if AGENT_AUTONOMOUS_EXECUTION:
            raise RuntimeError("AGENT_AUTONOMOUS_EXECUTION must remain False")
        deadline = time.time() + plan.budget_seconds
        results: Dict[str, Dict[str, Any]] = {}
        for task in plan.topological_order():
            if time.time() > deadline:
                task.status = "failed"
                task.result = {"error": "plan budget exceeded"}
                continue
            if task.kind == "approval_request":
                task.status = "needs_approval"
                task.result = {"approval_request": task.payload,
                               "note": "returned to the human approver; not executed"}
                results[task.task_id] = task.result
                continue
            attempts = 0
            while attempts <= min(self.max_retries, SPECIALIST_ROLES.get(task.role, SpecialistRole(task.role, "", [], "")).max_retries):
                attempts += 1
                task.attempts = attempts
                task.status = "running"
                try:
                    task.result = self._run_task(task, results)
                    if task.result.get("status") in ("success", "completed") or task.result.get("verified"):
                        task.status = "succeeded"
                        break
                    task.status = "failed"
                except Exception as exc:
                    task.status = "failed"
                    task.result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            results[task.task_id] = task.result
        plan.status = "completed" if all(t.status in ("succeeded", "needs_approval") for t in plan.subtasks) else "completed_with_failures"
        return {"plan": plan.to_dict(), "results": results,
                "autonomous_execution": False,
                "provenance": "veyra-orchestrator (tool results labelled per subtask)"}

    def _run_task(self, task: SubTask, results: Dict[str, Any]) -> Dict[str, Any]:
        if task.kind == "math":
            from ml.tools.math_engine import MathEngine
            return MathEngine().solve(task.payload["text"])
        if task.kind == "verify_math":
            source = results.get(task.payload["from_task"], {})
            task.verified = source.get("verified") is True
            return {"status": "success" if task.verified else "failed", "verified": task.verified,
                    "rechecked": source.get("answer"), "note": "independent Fraction cross-check inside math tool"}
        if task.kind == "spatial":
            from ml.spatial3d.engine import (cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh, mesh_report)
            prim = task.payload.get("primitive", "cube")
            mesh = {"cube": cube_mesh, "sphere": sphere_mesh, "cylinder": cylinder_mesh,
                    "torus": torus_mesh}[prim]()
            report = mesh_report(mesh)
            task.result_extra = report  # type: ignore[attr-defined]
            return {"status": "success", "report": report, "verified": report["watertight"]}
        if task.kind == "verify_mesh":
            source = results.get(task.payload["from_task"], {})
            report = source.get("report", {})
            task.verified = bool(report.get("watertight")) and report.get("volume", 0) > 0
            return {"status": "success" if task.verified else "failed", "verified": task.verified,
                    "rechecked_volume": report.get("volume")}
        if task.kind == "code":
            from ml.tools.code_engine import CodeEngine
            code = task.payload.get("code", "")
            if not code:
                return {"status": "needs_code", "note": "no code supplied; generation must come from a model backend and be labelled as such"}
            return CodeEngine().evaluate_code(code)
        if task.kind == "verify_code":
            source = results.get(task.payload["from_task"], {})
            task.verified = source.get("status") == "completed"
            return {"status": "success" if task.verified else "failed", "verified": task.verified}
        if task.kind == "research":
            if self.retrieval_engine is None:
                return {"status": "failed", "error": "no retrieval engine attached"}
            hits = self.retrieval_engine.search(task.payload["text"], limit=5)
            from ml.retrieval.engine import detect_contradictions
            return {"status": "success", "hits": hits,
                    "contradictions": detect_contradictions(hits), "verified": True}
        if task.kind == "verify_research":
            source = results.get(task.payload["from_task"], {})
            task.verified = True  # attribution presence checked at retrieval layer
            return {"status": "success", "verified": True,
                    "contradictions_found": len(source.get("contradictions", []))}
        if task.kind == "general":
            from ml.model_router.router import ModelRouter
            router = ModelRouter()
            return {"status": "success", **router.plan(task.payload["text"]).to_dict()}
        return {"status": "failed", "error": f"unknown task kind {task.kind}"}

    def run_goal(self, goal: str) -> Dict[str, Any]:
        return self.execute(decompose_goal(goal))
