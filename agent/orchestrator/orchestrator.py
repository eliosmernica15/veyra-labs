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

import math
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

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Plan":
        if not isinstance(data, dict) or not isinstance(data.get("subtasks"), list):
            raise ValueError("invalid plan payload")
        allowed = {"plan_id", "goal", "subtasks", "created_at", "budget_seconds", "status"}
        if set(data) - allowed:
            raise ValueError("unknown plan field")
        try:
            tasks = [SubTask(**task) for task in data["subtasks"]]
            plan = cls(plan_id=data["plan_id"], goal=data["goal"], subtasks=tasks,
                       created_at=data.get("created_at", time.time()),
                       budget_seconds=data.get("budget_seconds", 300), status=data.get("status", "planned"))
            plan.topological_order()
            return plan
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid plan fields") from exc

    def topological_order(self) -> List[SubTask]:
        if not isinstance(self.goal, str) or not 0 < len(self.goal) <= 4000 or not isinstance(self.plan_id, str) or not 0 < len(self.plan_id) <= 100:
            raise ValueError("invalid plan identity or goal")
        if isinstance(self.budget_seconds, bool) or not isinstance(self.budget_seconds, (int, float)) or not math.isfinite(self.budget_seconds) or not 0 < self.budget_seconds <= 3600:
            raise ValueError("plan budget must be in (0, 3600] seconds")
        if (isinstance(self.created_at, bool) or not isinstance(self.created_at, (int, float)) or
            not math.isfinite(self.created_at) or not isinstance(self.status, str) or self.status not in {"planned", "completed", "completed_with_failures", "needs_approval"}):
            raise ValueError("invalid plan timestamp or status")
        if not isinstance(self.subtasks, list) or len(self.subtasks) > 100 or any(not isinstance(t, SubTask) for t in self.subtasks):
            raise ValueError("plan must contain at most 100 subtasks")
        ids = [task.task_id for task in self.subtasks]
        if any(not isinstance(x, str) or not 0 < len(x) <= 100 for x in ids) or len(ids) != len(set(ids)):
            raise ValueError("task IDs must be nonempty and unique")
        for task in self.subtasks:
            if (not isinstance(task.title, str) or len(task.title) > 1000 or
                not isinstance(task.role, str) or len(task.role) > 100 or
                not isinstance(task.kind, str) or len(task.kind) > 100 or
                not isinstance(task.status, str) or task.status not in {"pending", "running", "succeeded", "failed", "needs_approval", "skipped"} or
                isinstance(task.attempts, bool) or not isinstance(task.attempts, int) or not 0 <= task.attempts <= 4 or
                not isinstance(task.result, dict) or task.verified not in (None, True, False)):
                raise ValueError("invalid task fields")
            if (not isinstance(task.payload, dict) or not isinstance(task.depends_on, list) or
                any(not isinstance(dep, str) or dep not in ids for dep in task.depends_on)):
                raise ValueError("task payload or dependencies invalid")
            if task.kind.startswith("verify_") and task.payload.get("from_task") not in task.depends_on:
                raise ValueError("verification must explicitly depend on its source task")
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
    if intent == "science":
        add("Compute science result (not a formal proof)", "mathematics", "science", {"text": goal})
    elif intent == "mathematics" or is_math_query(goal):
        t = add("Compute with the exact math tool", "mathematics", "math", {"text": goal})
        add("Independently verify the arithmetic result", "verification", "verify_math",
            {"from_task": t.task_id}, [t.task_id])
    elif intent == "spatial_3d":
        primitive = next((w for w in ("cube", "sphere", "cylinder", "torus") if w in goal.lower()), None)
        t = add(f"Generate and verify a {primitive} mesh", "spatial_3d", "spatial", {"primitive": primitive})
        add("Return mesh report (volume, watertightness, bounds)", "verification", "verify_mesh",
            {"from_task": t.task_id}, [t.task_id])
    elif intent == "coding":
        t = add("Analyse/execute code in the sandbox", "coding", "code", {"text": goal})
        add("Verify by sandboxed test execution", "verification", "verify_code",
            {"from_task": t.task_id}, [t.task_id])
    elif intent == "memory":
        add("Search user-scoped memory (no write implied)", "research", "memory", {"text": goal})
    elif intent == "research":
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
    def execute(self, plan: Plan, *, resume: bool = False, checkpoint_store: Any = None) -> Dict[str, Any]:
        """Execute a bounded plan after an explicit caller request.

        A dependency that fails or awaits approval blocks its dependants.
        The deadline is checked between steps, not a hard preemption for all
        operations. On resume, completed creators may be reused, but memory
        reads, verifier and approval steps are always re-run/re-requested.
        """
        if AGENT_AUTONOMOUS_EXECUTION:
            raise RuntimeError("AGENT_AUTONOMOUS_EXECUTION must remain False")
        if not 0 <= self.max_retries <= 3:
            raise ValueError("max_retries must be between 0 and 3")
        ordered = plan.topological_order()
        deadline = time.monotonic() + plan.budget_seconds
        results: Dict[str, Dict[str, Any]] = {}
        by_id = {task.task_id: task for task in ordered}
        snapshots: List[str] = []
        roles = {"math": "mathematics", "science": "mathematics", "spatial": "spatial_3d", "code": "coding",
                 "research": "research", "memory": "research", "general": "lead_architect", "approval_request": "security",
                 "verify_math": "verification", "verify_mesh": "verification", "verify_code": "verification",
                 "verify_research": "verification"}
        for task in ordered:
            if (resume and task.role == roles.get(task.kind) and task.status == "succeeded" and
                    not task.kind.startswith("verify_") and task.kind not in {"approval_request", "memory"} and
                    all(by_id[dep].status == "succeeded" for dep in task.depends_on)):
                results[task.task_id] = task.result
                continue
            task.verified = None
            if task.role != roles.get(task.kind):
                task.status, task.result = "failed", {"status": "error", "error": "role does not authorize this task kind"}
            elif any(by_id[dep].status != "succeeded" for dep in task.depends_on):
                task.status, task.result = "skipped", {"status": "skipped", "reason": "dependency failed or awaits approval"}
            elif time.monotonic() > deadline:
                task.status, task.result = "failed", {"status": "error", "error": "plan budget exceeded between steps"}
            elif task.kind == "approval_request":
                task.status = "needs_approval"
                task.result = {"status": "needs_approval", "approval_request": task.payload,
                               "note": "returned to the human approver; not executed"}
            else:
                attempts = 0
                while attempts <= min(self.max_retries, SPECIALIST_ROLES[task.role].max_retries):
                    attempts += 1
                    task.attempts = attempts
                    task.status = "running"
                    try:
                        task.result = self._run_task(task, results)
                        if task.result.get("status") in ("success", "completed"):
                            task.status = "succeeded"
                            break
                        task.status = "failed"
                        # Unsupported, unavailable or failed validation cannot be fixed by retrying blindly.
                        if task.result.get("status") != "error":
                            break
                    except Exception as exc:
                        task.status = "failed"
                        task.result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                    if time.monotonic() > deadline:
                        break
            results[task.task_id] = task.result
            if checkpoint_store is not None:
                snapshots.append(checkpoint_store.save(plan))
        if any(t.status in ("failed", "skipped") for t in plan.subtasks):
            plan.status = "completed_with_failures"
        elif any(t.status == "needs_approval" for t in plan.subtasks):
            plan.status = "needs_approval"
        else:
            plan.status = "completed"
        if checkpoint_store is not None:
            snapshots.append(checkpoint_store.save(plan))
        return {"plan": plan.to_dict(), "results": results, "checkpoints": snapshots,
                "autonomous_execution": False,
                "provenance": "veyra-orchestrator (tool results labelled per subtask)"}

    def _run_task(self, task: SubTask, results: Dict[str, Any]) -> Dict[str, Any]:
        if task.kind == "math":
            from ml.tools.math_engine import MathEngine
            return MathEngine().solve(task.payload["text"])
        if task.kind == "science":
            from ml.tools.science_engine import ScienceEngine
            return ScienceEngine().solve(task.payload["text"])
        if task.kind == "verify_math":
            from agent.orchestrator.verification import verify_fraction_result
            result = verify_fraction_result(results.get(task.payload["from_task"], {}))
            task.verified = result["verified"]
            return result
        if task.kind == "spatial":
            from ml.spatial3d.engine import (cube_mesh, sphere_mesh, cylinder_mesh, torus_mesh, mesh_report)
            prim = task.payload.get("primitive")
            if prim not in {"cube", "sphere", "cylinder", "torus"}:
                return {"status": "needs_input", "error": "specify a supported primitive; no mesh was generated"}
            mesh = {"cube": cube_mesh, "sphere": sphere_mesh, "cylinder": cylinder_mesh,
                    "torus": torus_mesh}[prim]()
            report = mesh_report(mesh)
            return {"status": "success", "primitive": prim, "report": report,
                    "geometry": {"vertices": [v.to_list() for v in mesh.vertices],
                                 "triangles": mesh.triangulated_faces()},
                    "verified": None, "note": "creator report; separate verification follows"}
        if task.kind == "verify_mesh":
            from agent.orchestrator.verification import verify_mesh_result
            result = verify_mesh_result(results.get(task.payload["from_task"], {}))
            task.verified = result["verified"]
            return result
        if task.kind == "code":
            from ml.tools.code_engine import CodeEngine
            code = task.payload.get("code", "")
            if not code:
                return {"status": "needs_code", "note": "no code supplied; generation must come from a model backend and be labelled as such"}
            tests = task.payload.get("test_code")
            result = CodeEngine().evaluate_code(code, test_code=tests)
            result["verification_input"] = {"code": code, "test_code": tests}
            return result
        if task.kind == "verify_code":
            source = results.get(task.payload["from_task"], {})
            inputs = source.get("verification_input") or {}
            tests = inputs.get("test_code")
            if not isinstance(inputs.get("code"), str) or not isinstance(tests, str) or not tests.strip():
                task.verified = False
                return {"status": "unverified", "verified": False,
                        "note": "a passing explicit test harness is required; execution alone is not verification"}
            from ml.tools.code_engine import CodeEngine
            recheck = CodeEngine().evaluate_code(inputs["code"], test_code=tests)
            task.verified = source.get("test_pass") is True and recheck.get("test_pass") is True
            return {"status": "success" if task.verified else "unverified", "verified": task.verified,
                    "verification_run": recheck.get("status"),
                    "note": "tests re-run in a separate isolated process; adequacy of user-supplied tests is not proven"}
        if task.kind == "memory":
            if self.memory_store is None:
                return {"status": "unavailable", "error": "no memory store attached; memory was not searched"}
            hits = self.memory_store.search(task.payload["text"], scope="user", owner_id=self.memory_owner)
            return {"status": "success" if hits else "unverified", "hits": hits,
                    "note": "user-scope memory read only; caller-supplied owner is not tenant authentication"}
        if task.kind == "research":
            if self.retrieval_engine is None:
                return {"status": "failed", "error": "no retrieval engine attached"}
            hits = self.retrieval_engine.search(task.payload["text"], limit=5)
            from ml.retrieval.engine import detect_contradictions
            return {"status": "success" if hits else "unverified", "hits": hits,
                    "contradictions": detect_contradictions(hits), "verified": False,
                    "note": "retrieval is attributed, not a verification of source truth"}
        if task.kind == "verify_research":
            source = results.get(task.payload["from_task"], {})
            hits = source.get("hits", [])
            task.verified = bool(hits) and all(bool(h.get("source")) and bool(h.get("attribution")) and len(h.get("sha256", "")) == 64 for h in hits)
            return {"status": "success" if task.verified else "unverified", "verified": task.verified,
                    "scope": "attribution metadata only; source claims are not fact-checked",
                    "contradictions_found": len(source.get("contradictions", []))}
        if task.kind == "general":
            from ml.model_router.router import ModelRouter
            router = ModelRouter()
            return {"status": "success", **router.plan(task.payload["text"]).to_dict()}
        return {"status": "failed", "error": f"unknown task kind {task.kind}"}

    def run_goal(self, goal: str) -> Dict[str, Any]:
        return self.execute(decompose_goal(goal))
