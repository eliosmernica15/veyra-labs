"""Long-horizon task graph: decompose goals into dependent subtasks."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable
import uuid


class NodeStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    BLOCKED = "blocked"
    DONE = "done"
    FAILED = "failed"


@dataclass
class TaskNode:
    node_id: str
    title: str
    depends_on: list[str] = field(default_factory=list)
    status: NodeStatus = NodeStatus.PENDING
    result: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class TaskGraph:
    goal: str
    nodes: dict[str, TaskNode] = field(default_factory=dict)

    def add(self, title: str, *, depends_on: Iterable[str] | None = None, node_id: str | None = None) -> TaskNode:
        nid = node_id or uuid.uuid4().hex[:10]
        if nid in self.nodes:
            raise ValueError(f"Duplicate node_id: {nid}")
        deps = list(depends_on or [])
        for dep in deps:
            if dep not in self.nodes and dep != nid:
                # allow forward refs only if already present; else reject
                raise ValueError(f"Unknown dependency: {dep}")
        node = TaskNode(node_id=nid, title=title, depends_on=deps)
        self.nodes[nid] = node
        self.refresh_ready()
        return node

    def refresh_ready(self) -> None:
        for node in self.nodes.values():
            if node.status in {NodeStatus.DONE, NodeStatus.FAILED, NodeStatus.RUNNING}:
                continue
            if all(self.nodes[dep].status == NodeStatus.DONE for dep in node.depends_on):
                node.status = NodeStatus.READY
            else:
                node.status = NodeStatus.BLOCKED if node.depends_on else NodeStatus.PENDING
                if not node.depends_on and node.status == NodeStatus.PENDING:
                    node.status = NodeStatus.READY

    def ready_nodes(self) -> list[TaskNode]:
        self.refresh_ready()
        return [node for node in self.nodes.values() if node.status == NodeStatus.READY]

    def mark_done(self, node_id: str, result: str | None = None) -> None:
        node = self.nodes[node_id]
        node.status = NodeStatus.DONE
        node.result = result
        self.refresh_ready()

    def mark_failed(self, node_id: str, result: str | None = None) -> None:
        node = self.nodes[node_id]
        node.status = NodeStatus.FAILED
        node.result = result
        self.refresh_ready()

    def is_complete(self) -> bool:
        return bool(self.nodes) and all(
            node.status in {NodeStatus.DONE, NodeStatus.FAILED} for node in self.nodes.values()
        )

    def summary(self) -> dict:
        return {
            "goal": self.goal,
            "nodes": [
                {
                    "id": node.node_id,
                    "title": node.title,
                    "status": node.status.value,
                    "depends_on": node.depends_on,
                    "result": node.result,
                }
                for node in self.nodes.values()
            ],
            "ready": [node.node_id for node in self.ready_nodes()],
            "complete": self.is_complete(),
        }


def decompose_goal(goal: str) -> TaskGraph:
    """Heuristic decomposition for coding/research-style goals (no LLM required)."""
    graph = TaskGraph(goal=goal)
    g = goal.casefold()
    understand = graph.add("Understand requirements and constraints")
    gather = graph.add("Gather relevant context / files", depends_on=[understand.node_id])
    if any(token in g for token in ("code", "bug", "fix", "implement", "refactor")):
        plan = graph.add("Draft implementation plan", depends_on=[gather.node_id])
        edit = graph.add("Apply code changes", depends_on=[plan.node_id])
        graph.add("Run tests / verify", depends_on=[edit.node_id])
    elif any(token in g for token in ("research", "explain", "summarize", "docs")):
        outline = graph.add("Outline answer structure", depends_on=[gather.node_id])
        graph.add("Write and verify final answer", depends_on=[outline.node_id])
    else:
        plan = graph.add("Plan approach", depends_on=[gather.node_id])
        graph.add("Execute and verify", depends_on=[plan.node_id])
    return graph
