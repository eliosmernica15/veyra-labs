"""Top-tier assistant orchestrator — wires safety, memory, skills, reasoning, tools."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ml.capabilities.artifacts import parse_artifacts
from ml.capabilities.constitutional import heuristic_check
from ml.capabilities.context_manager import chunk, pack_context
from ml.capabilities.memory import LongTermMemory
from ml.capabilities.multi_agent import MultiAgentDebate
from ml.capabilities.safety import classify
from ml.capabilities.skills import SkillRuntime
from ml.capabilities.thinking_budget import plan_thinking
from ml.capabilities.prompt_cache import PromptCache
from ml.inference.tool_calling import parse_tool_calls
from ml.capabilities.computer_use import parse_computer_actions
from ml.capabilities.code_interpreter import parse_code_cells, static_safety_scan
from ml.capabilities.web_search import parse_search_requests


GenerateFn = Callable[[str], str]


@dataclass
class OrchestratorResult:
    answer: str
    allowed: bool
    strategy: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    computer_actions: list[dict[str, Any]] = field(default_factory=list)
    code_cells: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    artifacts: list[dict[str, str]] = field(default_factory=list)
    memory_used: list[str] = field(default_factory=list)
    skills_used: list[str] = field(default_factory=list)
    safety: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


class TopTierOrchestrator:
    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        memory: LongTermMemory | None = None,
        skills: SkillRuntime | None = None,
        cache: PromptCache | None = None,
        enable_debate_on_hard: bool = True,
    ):
        self.generate_fn = generate_fn
        self.memory = memory or LongTermMemory()
        self.skills = skills or SkillRuntime()
        self.cache = cache or PromptCache()
        self.enable_debate_on_hard = enable_debate_on_hard

    def respond(self, user_message: str, *, system: str = "") -> OrchestratorResult:
        safety = classify(user_message)
        if not safety.allowed:
            return OrchestratorResult(
                answer=safety.rewrite or "I can't help with that request.",
                allowed=False,
                strategy="safety_block",
                safety={"category": safety.category, "rationale": safety.rationale},
            )

        plan = plan_thinking(user_message)
        memories = self.memory.recall(user_message, top_k=4)
        memory_block = self.memory.context_block(user_message, top_k=4)
        matched_skills = self.skills.match(user_message, top_k=2)
        skill_block = "\n\n".join(skill.system_fragment() for skill in matched_skills)

        packed = pack_context([
            chunk("system", system or "You are Veyra, a careful research assistant."),
            chunk("system", skill_block) if skill_block else chunk("system", ""),
            chunk("memory", memory_block) if memory_block else chunk("memory", ""),
            chunk("user", f"Instruction: {user_message}\nResponse:"),
        ])

        cache_key = self.cache.make_key(plan.strategy, packed)
        cached = self.cache.get(cache_key)
        if isinstance(cached, str):
            raw = cached
            strategy = f"{plan.strategy}+cache"
        elif plan.strategy == "react" or plan.difficulty == "tool":
            raw = self.generate_fn(packed)
            strategy = "tool_aware"
        elif plan.difficulty == "hard" and self.enable_debate_on_hard:
            debate = MultiAgentDebate(self.generate_fn, rounds=1)
            result = debate.run(user_message)
            raw = result.final_answer
            strategy = "multi_agent_debate"
        else:
            # sample multiple and keep last (lightweight consistency)
            samples = []
            for i in range(plan.sample_count):
                samples.append(self.generate_fn(packed))
            raw = samples[-1]
            strategy = f"cot_x{plan.sample_count}"
            self.cache.set(cache_key, raw)

        constitutional = heuristic_check(raw)
        answer = raw if constitutional.passed else constitutional.revised_prompt

        # extract side-channel proposals
        tools = parse_tool_calls(raw)
        computer = parse_computer_actions(raw)
        cells = parse_code_cells(raw)
        unsafe_code = []
        for cell in cells:
            unsafe_code.extend(static_safety_scan(cell.code))
        searches = parse_search_requests(raw)
        artifacts = parse_artifacts(raw)

        # write episodic memory of the exchange
        self.memory.add(
            f"User asked: {user_message[:180]} | Answered via {strategy}",
            kind="episodic",
            importance=0.55 if plan.difficulty != "easy" else 0.35,
            tags=["dialog", plan.difficulty],
        )

        return OrchestratorResult(
            answer=answer,
            allowed=True,
            strategy=strategy,
            tool_calls=[{"name": t.name, "arguments": t.arguments} for t in tools],
            computer_actions=[{"action": a.action, "args": a.args} for a in computer],
            code_cells=[c.code for c in cells],
            search_queries=[s.query for s in searches],
            artifacts=[{"type": a.artifact_type, "title": a.title, "content": a.content} for a in artifacts],
            memory_used=[m.content for m in memories],
            skills_used=[s.skill_id for s in matched_skills],
            safety={"category": "ok", "constitutional_pass": constitutional.passed},
            meta={
                "thinking_plan": {
                    "difficulty": plan.difficulty,
                    "samples": plan.sample_count,
                    "max_new_tokens": plan.max_new_tokens,
                    "strategy": plan.strategy,
                },
                "code_safety_issues": unsafe_code,
                "cache": self.cache.stats(),
                "autonomous_execution": False,
            },
        )
